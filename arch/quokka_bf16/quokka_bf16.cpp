/* quokka_bf16 -- Quokka-40B dense, bf16 weights and bf16 activations.
 *
 * Built from arch/quokka_fp8/quokka_fp8.cpp with QUOKKA_BF16=1 so every Quokka variant
 * (bf16, fp8, w8a8) shares one source body. */
#define QUOKKA_BF16    1
#define QUOKKA_NS      quokka_bf16
#define QUOKKA_ARCH_ID "quokka"
#include "../quokka_fp8/quokka_fp8.cpp"
#undef QUOKKA_BF16
#undef QUOKKA_NS
#undef QUOKKA_ARCH_ID
