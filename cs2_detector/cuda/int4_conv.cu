#include <cuda_runtime.h>
#include <stdint.h>

namespace {

struct Shape {
    int height, width, inputs, outputs, kernel, stride, padding;
    int out_height, out_width;
};

__device__ unsigned nibble(const uint8_t* row, int index) {
    return (row[index / 2] >> (4 * (index % 2))) & 15;
}

__device__ int signed_nibble(unsigned code) {
    return static_cast<int>(code ^ 8) - 8;
}

__device__ unsigned activation_fragment(
    const uint8_t* input, int position, int first, const Shape& shape
) {
    const int area = shape.out_height * shape.out_width;
    const int batch = position / area;
    const int out_y = position % area / shape.out_width;
    const int out_x = position % shape.out_width;
    const int reduction = shape.kernel * shape.kernel * shape.inputs;
    const int pitch = (shape.inputs + 1) / 2;
    if (shape.inputs % 8 == 0) {
        if (first >= reduction) return 0;
        const int tap = first / shape.inputs;
        const int y = out_y * shape.stride + tap / shape.kernel - shape.padding;
        const int x = out_x * shape.stride + tap % shape.kernel - shape.padding;
        if (static_cast<unsigned>(y) >= shape.height || static_cast<unsigned>(x) >= shape.width) {
            return 0;
        }
        const auto* row = input + ((batch * shape.height + y) * shape.width + x) * pitch;
        return reinterpret_cast<const unsigned*>(row)[first % shape.inputs / 8];
    }
    unsigned fragment = 0;
    for (int i = 0; i < 8; ++i) {
        const int k = first + i;
        if (k >= reduction) break;
        const int tap = k / shape.inputs;
        const int y = out_y * shape.stride + tap / shape.kernel - shape.padding;
        const int x = out_x * shape.stride + tap % shape.kernel - shape.padding;
        if (static_cast<unsigned>(y) < shape.height && static_cast<unsigned>(x) < shape.width) {
            const auto* row = input + ((batch * shape.height + y) * shape.width + x) * pitch;
            fragment |= nibble(row, k % shape.inputs) << (4 * i);
        }
    }
    return fragment;
}

// Weights are packed output-channel first and zero padded to a multiple of 64 taps.
__device__ unsigned weight_fragment(const uint8_t* weights, int channel, int first, int pitch) {
    return reinterpret_cast<const unsigned*>(weights + channel * pitch)[first / 8];
}

// Each channel has an integer affine transform. An optional table maps its result
// in [-128, 127] to an INT4 code, for a fused SiLU or hard sigmoid epilogue.
struct Requantization {
    const int32_t* multipliers;
    const int64_t* biases;
    const uint8_t* table;
    int shift;
};

__device__ unsigned requantize(int accumulator, int channel, const Requantization& quant) {
    const int64_t value = static_cast<int64_t>(accumulator) * quant.multipliers[channel]
        + quant.biases[channel];
    const int64_t magnitude = value < 0 ? -value : value;
    const int64_t rounded = (magnitude + (int64_t{1} << (quant.shift - 1))) >> quant.shift;
    const int64_t code = value < 0 ? -rounded : rounded;
    if (quant.table) return quant.table[max(int64_t{-128}, min(int64_t{127}, code)) + 128] & 15;
    return static_cast<unsigned>(max(int64_t{-8}, min(int64_t{7}, code))) & 15;
}

template <bool Pack>
__device__ void store_pair(
    void* output, int position, int channel, int first, int second,
    const Shape& shape, const Requantization& quant
) {
    if (Pack) {
        unsigned pair = requantize(first, channel, quant);
        if (channel + 1 < shape.outputs) pair |= requantize(second, channel + 1, quant) << 4;
        static_cast<uint8_t*>(output)[position * ((shape.outputs + 1) / 2) + channel / 2] = pair;
    } else {
        auto* row = static_cast<int*>(output) + position * shape.outputs;
        row[channel] = first;
        if (channel + 1 < shape.outputs) row[channel + 1] = second;
    }
}

template <bool Pack>
__global__ void dense(
    const uint8_t* input, const uint8_t* weights, void* output,
    int positions, Shape shape, Requantization quant
) {
    const int lane = threadIdx.x % 32;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int channel_tiles = (shape.outputs + 7) / 8;
    const int base_position = tile / channel_tiles * 16;
    if (base_position >= positions) return;
    const int base_channel = tile % channel_tiles * 8;
    const int position = base_position + lane / 4;
    const int channel = base_channel + lane / 4;
    const int offset = lane % 4 * 8;
    const int reduction = shape.kernel * shape.kernel * shape.inputs;
    const int weight_pitch = ((reduction + 63) / 64) * 32;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int k = 0; k < reduction; k += 64) {
        const int first = k + offset;
        unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
        if (position < positions) {
            a0 = activation_fragment(input, position, first, shape);
            a2 = activation_fragment(input, position, first + 32, shape);
        }
        if (position + 8 < positions) {
            a1 = activation_fragment(input, position + 8, first, shape);
            a3 = activation_fragment(input, position + 8, first + 32, shape);
        }
        if (channel < shape.outputs) {
            b0 = weight_fragment(weights, channel, first, weight_pitch);
            b1 = weight_fragment(weights, channel, first + 32, weight_pitch);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
    const int out_channel = base_channel + lane % 4 * 2;
    if (out_channel < shape.outputs) {
        if (position < positions) {
            store_pair<Pack>(output, position, out_channel, c0, c1, shape, quant);
        }
        if (position + 8 < positions) {
            store_pair<Pack>(output, position + 8, out_channel, c2, c3, shape, quant);
        }
    }
}

// With just one input and output channel per group, warps would spend most
// Tensor Core lanes multiplying zeros. Use packed operands and integer MACs.
template <bool Pack>
__global__ void depthwise(
    const uint8_t* input, const uint8_t* weights, void* output,
    int positions, Shape shape, Requantization quant
) {
    const int pairs = (shape.outputs + 1) / 2;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= positions * pairs) return;
    const int position = index / pairs;
    const int channel = index % pairs * 2;
    const int area = shape.out_height * shape.out_width;
    const int batch = position / area;
    const int origin_y = position % area / shape.out_width * shape.stride - shape.padding;
    const int origin_x = position % shape.out_width * shape.stride - shape.padding;
    const int taps = shape.kernel * shape.kernel;
    const int pitch = ((taps + 63) / 64) * 32;
    int first = 0, second = 0;
    for (int tap = 0; tap < taps; ++tap) {
        const int y = origin_y + tap / shape.kernel;
        const int x = origin_x + tap % shape.kernel;
        if (static_cast<unsigned>(y) < shape.height && static_cast<unsigned>(x) < shape.width) {
            const int value = input[((batch * shape.height + y) * shape.width + x) * pairs + channel / 2];
            first += signed_nibble(value & 15) * signed_nibble(nibble(weights + channel * pitch, tap));
            if (channel + 1 < shape.outputs) {
                second += signed_nibble(value >> 4)
                    * signed_nibble(nibble(weights + (channel + 1) * pitch, tap));
            }
        }
    }
    store_pair<Pack>(output, position, channel, first, second, shape, quant);
}

template <bool Pack>
void launch(
    const uint8_t* input, const uint8_t* weights, void* output, int positions,
    Shape shape, Requantization quant, bool grouped, cudaStream_t stream
) {
    constexpr int threads = 128;
    if (grouped) {
        const int pairs = positions * ((shape.outputs + 1) / 2);
        depthwise<Pack><<<(pairs + threads - 1) / threads, threads, 0, stream>>>(
            input, weights, output, positions, shape, quant
        );
    } else {
        const int warps = ((positions + 15) / 16) * ((shape.outputs + 7) / 8);
        dense<Pack><<<(warps + 3) / 4, threads, 0, stream>>>(
            input, weights, output, positions, shape, quant
        );
    }
}

}  // namespace

extern "C" int cs2_int4_conv(
    const uint8_t* input, const uint8_t* weights, void* output,
    int batch, int height, int width, int inputs, int outputs,
    int kernel, int stride, int padding, int groups,
    const int32_t* multipliers, const int64_t* biases, const uint8_t* table,
    int shift, cudaStream_t stream
) {
    const bool grouped = groups != 1;
    if (batch < 1 || height < 1 || width < 1 || inputs < 1 || outputs < 1
        || kernel < 1 || stride < 1 || padding < 0
        || height + 2 * padding < kernel || width + 2 * padding < kernel
        || (grouped && (groups != inputs || groups != outputs))
        || (multipliers && (!biases || shift < 1 || shift > 55))) {
        return cudaErrorInvalidValue;
    }
    const Shape shape {
        height, width, inputs, outputs, kernel, stride, padding,
        (height + 2 * padding - kernel) / stride + 1,
        (width + 2 * padding - kernel) / stride + 1,
    };
    const int positions = batch * shape.out_height * shape.out_width;
    const Requantization quant {multipliers, biases, table, shift};
    if (multipliers) {
        launch<true>(input, weights, output, positions, shape, quant, grouped, stream);
    } else {
        launch<false>(input, weights, output, positions, shape, quant, grouped, stream);
    }
    return cudaGetLastError();
}
