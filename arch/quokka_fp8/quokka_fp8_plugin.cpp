/* quokka_fp8_plugin.cpp -- multi-claim wrapper compiling Quokka-40B dense
 * (fp8_e4m3 and w8a8_fwht128) into a single quokka_fp8.so plugin. */
#define RAD_ARCH_NO_EXPORTS

#include "quokka_fp8.cpp"

#undef QUOKKA_W8A8
#undef QUOKKA_NS
#undef QUOKKA_ARCH_ID
#define QUOKKA_W8A8    1
#define QUOKKA_NS      quokka_w8a8
#define QUOKKA_ARCH_ID "quokka"
#include "quokka_fp8.cpp"

#undef RAD_ARCH_NO_EXPORTS

namespace quokka_dispatch {

static int g_variant[rad::arch::MAX_SLOTS];

static int pick(const RadModelMeta* m) {
    const bool w8a8 = m && m->quant && std::strcmp(m->quant, "w8a8_fwht128") == 0;
    return w8a8 ? 1 : 0;
}

static int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* c) {
    const int slot = rad_build_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) return RAD_E_INVAL;
    const int v = pick(m);
    g_variant[slot] = v;
    switch (v) {
    case 0: return quokka_fp8::declare(b, m, c);
    case 1: return quokka_w8a8::declare(b, m, c);
    }
    return RAD_E_INVAL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    switch (g_variant[rad_slot(c)]) {
    case 0: quokka_fp8::step(c, batch); return;
    case 1: quokka_w8a8::step(c, batch); return;
    }
}

static int probe(const RadModelMeta* m, RadArchProbe* out) {
    switch (pick(m)) {
    case 0: return quokka_fp8::probe(m, out);
    case 1: return quokka_w8a8::probe(m, out);
    }
    return RAD_E_INVAL;
}

}  /* namespace quokka_dispatch */

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(quokka_dispatch)
RAD_ARCH_PLUGIN_CLAIMS_NAMED(quokka_dispatch, "quokka_fp8", "0.1.0",
    "Quokka-40B dense, block-scaled fp8 and rotated int8 (w8a8_fwht128), with an f32 relay after layer 43",
    { "quokka", "", 0, 0 },
    { "quokka", "fp8_e4m3", 0, 0 },
    { "quokka", "w8a8_fwht128", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
