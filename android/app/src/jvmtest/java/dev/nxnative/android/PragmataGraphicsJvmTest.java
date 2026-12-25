package dev.nxnative.android;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import static dev.nxnative.android.PragmataGraphics.*;

public final class PragmataGraphicsJvmTest {
    private static void expect(Object actual, Object expected) {
        if (!java.util.Objects.equals(actual, expected)) throw new AssertionError(actual + " != " + expected);
    }

    public static void main(String[] args) throws java.io.IOException {
        expect(enabled(LAB, TITLE), true);
        expect(enabled(LAB, "0400FC2022C9E000"), false);
        expect(enabled("dev.nxnative.android", TITLE), false);
        expect(enabled(LAB, null), false);
        expect(defaults(true), Map.ofEntries(
                Map.entry(MODE, "5"), Map.entry(POWER, "balanced"), Map.entry(PRESENT, "bicubic"),
                Map.entry(CLARITY, "1"), Map.entry(SHARP, "20"), Map.entry(MARGIN, "1"), Map.entry(RETURN, "1"),
                Map.entry(WINDOW, "300"), Map.entry(COOLDOWN, "15"), Map.entry(FEEDBACK, "30"),
                Map.entry(PIN, "1"), Map.entry(SPIN, "1"), Map.entry("DM_FG_CUT", "repeat"),
                Map.entry("DM_VK_IMG_KEEP_GPU", "1"), Map.entry("DM_VK_IMG_COLD_PRESSURE", "1"),
                Map.entry("DM_VK_IMG_PRUNE_BATCH_IDS", "1"), Map.entry("DM_VK_SCRATCH_PRESSURE_TRIM", "1")));
        expect(defaults(false).get(MODE), "3");
        expect(List.of(POWERS), List.of("low", "balanced", "turbo", "burst"));
        expect(java.util.Arrays.toString(DlssTune.MODE_DLSS), "[3, 2, 1, 4, 5]");
        expect(List.of(DlssTune.SCREEN_KEYS), List.of("nearest", "bilinear", "bicubic", "fsr1", "sgsr1", "device"));
        for (int i = 0; i < DlssTune.SCREEN_DEVICE; i++) expect(livePresentation(i), true);
        expect(livePresentation(DlssTune.SCREEN_DEVICE), false);
        expect(livePresentation(-1), false);

        var global = List.of(MODE + "=4");
        var extra = List.of(MODE + "=2", PRESENT + "=bicubic");
        var title = List.of(MODE + "=3", MODE + "=5", "DM_SAVE=/keep/real-save");
        var advanced = new String[] {"1", "game"};
        expect(inherited(MODE, "5", advanced, global, extra, title), new Inherited("5", Source.TITLE_FILE));
        expect(inherited(MODE, "5", advanced, global, extra, List.of()), new Inherited("2", Source.EXTRA_ENV));
        expect(inherited(MODE, "5", advanced, global, List.of(), List.of()), new Inherited("4", Source.GLOBAL_FILE));
        expect(inherited(MODE, "5", advanced, List.of(), List.of(), List.of()), new Inherited("1", Source.TITLE_ADVANCED));
        expect(inherited(MODE, "5", new String[] {"3", "global"}, List.of(), List.of(), List.of()), new Inherited("3", Source.GLOBAL_ADVANCED));
        expect(inherited(MODE, "5", null, List.of(), List.of(), List.of()), new Inherited("5", Source.DEFAULT));

        List<String> original = lines(defaults(true));
        original.add(MODE + "=1");
        original.addAll(global);
        original.addAll(extra);
        original.addAll(title);
        original.addAll(List.of("DM_KEEP=exact=value", CIVAC + "=0", RETURN + "=1", RETURN + "=0"));
        expect(value(original, MODE), "5");
        var merged = new ArrayList<>(original);
        apply(merged, Map.of(MODE, "3", PRESENT, "nearest", RETURN, "0"));
        expect(value(merged, MODE), "3");
        expect(value(merged, PRESENT), "nearest");
        expect(value(merged, RETURN), "0");
        expect(value(merged, MARGIN), "1");
        expect(value(merged, CIVAC), "1");
        expect(merged.stream().filter(s -> s.startsWith(MODE + "=")).count(), 1L);
        expect(merged.stream().filter(s -> s.startsWith(CIVAC + "=")).count(), 1L);
        expect(value(merged, "DM_SAVE"), "/keep/real-save");
        expect(value(merged, "DM_KEEP"), "exact=value");
        // A reopened game in Automatic uses the original untouched environment, including legacy keys.
        merged = new ArrayList<>(original);
        apply(merged, Map.of());
        expect(value(merged, MODE), "5");
        expect(value(original, CIVAC), "0");
        expect(pref(MODE), "pragmata_graphics_DM_VK_DLSS");

        expect(List.of(RENDER_SCALES), List.of("100", "92", "83"));
        expect(List.of(KEYS).contains(RENDER_SCALE), true); // Reset this title's preferences with the other managed rows.
        expect(pref(RENDER_SCALE), "pragmata_graphics_DM_VK_RENDER_SCALE");
        var titleScale = List.of(RENDER_SCALE + "=83", "DM_SAVE=/keep/real-save");
        var globalScale = List.of(RENDER_SCALE + "=92");
        var extraScale = List.of(RENDER_SCALE + "=92", RENDER_SCALE + "=100");
        expect(renderScale(null, extraScale, titleScale, globalScale, "92"), "100"); // log2.txt
        expect(renderScale(null, List.of(), titleScale, globalScale, "92"), "83");
        expect(renderScale(null, List.of(), List.of(), globalScale, "83"), "92");
        expect(renderScale(null, List.of(), List.of(), List.of(), "83"), "83");
        expect(renderScale(null, List.of(), List.of(), List.of(), null), "100");
        expect(renderScale("0", List.of(RENDER_SCALE + "=87"), titleScale, globalScale, "92"), "83");
        expect(renderScale("92", extraScale, titleScale, globalScale, "83"), "92");
        for (String scale : RENDER_SCALES) {
            var stored = Map.of(pref(RENDER_SCALE), scale);
            for (int launch = 0; launch < 2; launch++) {
                var env = new ArrayList<>(List.of(RENDER_SCALE + "=83", "DM_KEEP=exact=value"));
                env.addAll(globalScale);
                env.addAll(extraScale);
                env.addAll(titleScale);
                String resolved = renderScale(stored.get(pref(RENDER_SCALE)), extraScale, titleScale, globalScale, "83");
                apply(env, Map.of(RENDER_SCALE, resolved));
                expect(env.stream().filter(line -> line.startsWith(RENDER_SCALE + "=")).toList(),
                        List.of(RENDER_SCALE + "=" + scale));
                expect(value(env, "DM_SAVE"), "/keep/real-save");
                expect(value(env, "DM_KEEP"), "exact=value");
            }
        }

        Backend state = updateBackend(null, "FSR4 NPU: HTP v79 initialized");
        expect(state, null);
        state = updateBackend(state, "[dm] [vk] FSR4 NPU inference: 768x432 to 1536x864");
        expect(state, Backend.FSR4);
        state = updateBackend(state, "FSR4 NPU fallback: rendered with Snapdragon GSR2");
        expect(state, Backend.FALLBACK_GSR2);
        state = updateBackend(state, "DLSS stand-in (GSR2 3-pass + RCAS): 768x432");
        expect(state, Backend.FALLBACK_GSR2);
        state = updateBackend(state, "FSR4 NPU fallback: GSR2/FSR 1 unavailable, entering the existing copy path");
        expect(updateBackend(state, "DLSS stand-in (bilinear):"), Backend.FALLBACK_COPY);
        expect(updateBackend(state, "FSR4 NPU inference: frame 120"), Backend.FSR4);
        expect(updateBackend(null, "FSR4 NPU fallback: rendered with FSR 1"), Backend.FALLBACK_FSR1);
        expect(updateBackend(null, "FSR 3.1 evaluation: 768x432"), Backend.FSR3);
        if (args.length == 1) {
            state = null;
            try (var lines = java.nio.file.Files.lines(java.nio.file.Path.of(args[0]))) {
                for (String line : (Iterable<String>) lines::iterator) state = updateBackend(state, line);
            }
            expect(state, Backend.FSR4);
        }
        expect(BatteryTelemetry.line(-1250000, 4000, 263, 79, "discharging", 2),
                "[battery] current_uA=-1250000 voltage_mV=4000 net_battery_W=-5.000 temp_C=26.3 level_pct=79 status=discharging plugged=2");
        expect(BatteryTelemetry.line(500000, 4200, 228, 80, "charging", 1),
                "[battery] current_uA=500000 voltage_mV=4200 net_battery_W=+2.100 temp_C=22.8 level_pct=80 status=charging plugged=1");
        expect(BatteryTelemetry.line(0, 3900, 210, 100, "full", 4).contains("net_battery_W=+0.000"), true);
        expect(BatteryTelemetry.line(Integer.MIN_VALUE, -1, Integer.MIN_VALUE, -1, "unknown", -1),
                "[battery] current_uA=NA voltage_mV=NA net_battery_W=NA temp_C=NA level_pct=NA status=unknown plugged=NA");
        expect(BatteryTelemetry.line(10000, 0, 0, 0, "not_charging", 0).contains("net_battery_W=NA"), true);
        expect(List.of(FSR4_GRAPHS), List.of("0", "1", "3"));
        expect(List.of(FSR4_OPTS), List.of("off", "standard", "aggressive"));
        expect(List.of(GSR2_QUALITIES), List.of("0", "1", "2", "3"));
        expect(uiFallback(FSR4_GRAPH), "0");
        expect(uiFallback(FSR4_OPT), "off");
        expect(uiFallback(GSR2_QUALITY), "0");
        var optEnv = new ArrayList<>(List.of(FSR4_GRAPH + "=0", FSR4_CIVAC_OUT + "=1", "DM_SAVE=/keep/real-save"));
        apply(optEnv, Map.of(FSR4_GRAPH, "1", FSR4_OPT, "standard", FSR4_ASYNC, "1", GSR2_QUALITY, "1", RCAS_PRE, "1"));
        expect(value(optEnv, FSR4_GRAPH), "1");
        expect(value(optEnv, FSR4_CIVAC_THREADS), "2");
        expect(value(optEnv, FSR4_BUS_MAX), "1");
        expect(value(optEnv, FSR4_SKIP_X0), "1");
        expect(value(optEnv, FSR4_BATCH_BAR), "1");
        expect(value(optEnv, FSR4_CIVAC_OUT), "1");
        expect(value(optEnv, FSR4_ASYNC), "1");
        expect(value(optEnv, FSR4_ASYNC_COPY), "1");
        expect(value(optEnv, GSR2_QUALITY), "1");
        expect(value(optEnv, RCAS_PRE), "1");
        expect(value(optEnv, FSR4_OPT), null); // Compound UI selector must never leak raw PRG_FSR4_OPT into env.
        expect(value(optEnv, "DM_SAVE"), "/keep/real-save");
        var aggEnv = new ArrayList<>(optEnv);
        apply(aggEnv, Map.of(FSR4_OPT, "aggressive", FSR4_ASYNC, "0"));
        expect(value(aggEnv, FSR4_CIVAC_OUT), "0");
        expect(value(aggEnv, FSR4_ASYNC), "0");
        expect(value(aggEnv, FSR4_ASYNC_COPY), "0");
        expect(inheritedFsr4Options(key -> null), "off");
        expect(inheritedFsr4Options(key -> value(optEnv, key)), "standard");
        expect(inheritedFsr4Options(key -> value(aggEnv, key)), "aggressive");
        expect(inheritedFsr4Options(override -> FSR4_CIVAC_OUT.equals(override) ? "0" : null), CUSTOM);
        expect(List.of(PQ_IDLE_CAPS), List.of("0", "128", "256", "512", "1024"));
        expect(List.of(EXEC_SLOT_COUNTS), List.of("8", "12", "16"));
        expect(List.of(KEYS).contains(EXEC_SLOTS), true);
        expect(uiFallback(EXEC_SLOTS), "8");
        expect(defaults(true).containsKey(EXEC_SLOTS), false);
        for (String key : List.of(GW_OVERLAP, DS_STORE, STENCIL_UINT, MEMU_GATHER, MEMU_ARENA_FIT,
                MEMU_SLIM_PRIMID, MEMU_INTERLEAVED_V4, MEMU_CS_VEC4, MEMU_ARENA_POLICY, SPV_HOIST_IMG_SIZE,
                SPV_PQ_GUARD_SPLIT, SPV_PQ_IDLE_CAP, TEX_TABLE_RUNS, TEX_BANDS_SMALL, TEX_POOL_LIFETIME,
                BINDLESS_DESC_BUF, MEMU_WAVE64, POOL_SET_GENERATIONS, VRS, GSR2_HDR_HISTORY, GSR2_HCR_EDGES,
                GSR2_CLEAN_HDR, GSR2_FUSED)) {
            expect(List.of(KEYS).contains(key), true);
            expect(uiFallback(key), "0");
            var raw = new ArrayList<>(List.of(key + "=0", "DM_SAVE=/keep/real-save", key + "=1"));
            apply(raw, Map.of());
            expect(value(raw, key), "1");
            apply(raw, Map.of(key, "0"));
            expect(raw.stream().filter(kv -> kv.startsWith(key + "=")).toList(), List.of(key + "=0"));
            expect(value(raw, "DM_SAVE"), "/keep/real-save");
        }
        expect(defaults(true).keySet().stream().noneMatch(List.of(GW_OVERLAP, DS_STORE, STENCIL_UINT, MEMU_GATHER, MEMU_ARENA_FIT,
                MEMU_SLIM_PRIMID, MEMU_INTERLEAVED_V4, MEMU_CS_VEC4, MEMU_ARENA_POLICY, SPV_HOIST_IMG_SIZE,
                SPV_PQ_GUARD_SPLIT, SPV_PQ_IDLE_CAP, EXEC_SLOTS, TEX_TABLE_RUNS, TEX_BANDS_SMALL, TEX_POOL_LIFETIME,
                BINDLESS_DESC_BUF, MEMU_WAVE64, POOL_SET_GENERATIONS, VRS, VRS_COARSE,
                GSR2_HDR_HISTORY, GSR2_HCR_EDGES, GSR2_CLEAN_HDR, GSR2_FUSED)::contains), true);
        // Verify CAND57 integrated controls: VRS emits VRS+VRS_COARSE, mutual exclusion DB vs PoolGen, Fused vs Sharp>0, fused backend recognition.
        var c57 = new ArrayList<>(lines(defaults(true)));
        apply(c57, Map.of(MODE, "3", GSR2_QUALITY, "1", GSR2_CLEAN_HDR, "1", GSR2_FUSED, "1", POOL_SET_GENERATIONS, "1", VRS, "1"));
        expect(value(c57, VRS), "1");
        expect(value(c57, VRS_COARSE), "1");
        expect(value(c57, POOL_SET_GENERATIONS), "1");
        expect(value(c57, BINDLESS_DESC_BUF), "0");
        expect(value(c57, GSR2_CLEAN_HDR), "1");
        expect(value(c57, GSR2_FUSED), "1");
        expect(value(c57, SHARP), "0");
        var c57Conflict = new ArrayList<>(lines(defaults(true)));
        apply(c57Conflict, Map.of(BINDLESS_DESC_BUF, "1", POOL_SET_GENERATIONS, "1", GSR2_FUSED, "1", SHARP, "15", VRS, "0"));
        expect(value(c57Conflict, BINDLESS_DESC_BUF), "1");
        expect(value(c57Conflict, POOL_SET_GENERATIONS), "0");
        expect(value(c57Conflict, GSR2_FUSED), "0");
        expect(value(c57Conflict, SHARP), "15");
        expect(value(c57Conflict, VRS), "0");
        expect(value(c57Conflict, VRS_COARSE), "0");
        expect(updateBackend(null, "DLSS stand-in (GSR2 3-pass fused): 704x396 -> 1536x864"), Backend.GSR2);
        var offEnv = new ArrayList<>(aggEnv);
        apply(offEnv, Map.of(FSR4_OPT, "off"));
        expect(value(offEnv, FSR4_CIVAC_THREADS), "1");
        expect(value(offEnv, FSR4_BUS_MAX), "0");
        expect(value(offEnv, FSR4_SKIP_X0), "0");
        expect(value(offEnv, FSR4_BATCH_BAR), "0");
        expect(value(offEnv, FSR4_CIVAC_OUT), "1");

        // Verify CAND93 dual output profile (864p default vs native 720p), independence from RENDER_SCALE, and zero leakage.
        expect(List.of(OUTPUT_PROFILES), List.of("864p", "720p"));
        expect(List.of(KEYS).contains(OUTPUT_PROFILE), true);
        expect(uiFallback(OUTPUT_PROFILE), "864p");
        expect(defaults(true).containsKey(OUTPUT_PROFILE), false);
        expect(inheritedOutputProfile(k -> null), "864p");
        expect(inheritedOutputProfile(k -> OPMODE.equals(k) ? "1" : null), "864p");
        expect(inheritedOutputProfile(k -> OPMODE.equals(k) ? "1" : (GRAPHICS_SCALE.equals(k) ? "2" : null)), "720p");
        expect(inheritedOutputProfile(k -> OPMODE.equals(k) ? "0" : (GRAPHICS_SCALE.equals(k) ? "1" : null)), CUSTOM);
        var env720 = new ArrayList<>(lines(defaults(true)));
        env720.add("DM_SAVE=/keep/real-save");
        apply(env720, Map.of(OUTPUT_PROFILE, "720p", RENDER_SCALE, "92"));
        expect(value(env720, OPMODE), "1");
        expect(value(env720, GRAPHICS_SCALE), "2");
        expect(value(env720, FSR4_GRAPH), "3"); // Defaults to P26-720 when unset in FSR4 mode.
        expect(value(env720, RENDER_SCALE), "92"); // Independent of output profile.
        expect(value(env720, OUTPUT_PROFILE), null); // Never leaks raw compound key.
        expect(value(env720, "DM_SAVE"), "/keep/real-save");
        // Explicit graph choice wins in 720p mode.
        var env720ExplicitGraph = new ArrayList<>(lines(defaults(true)));
        apply(env720ExplicitGraph, Map.of(OUTPUT_PROFILE, "720p", FSR4_GRAPH, "1"));
        expect(value(env720ExplicitGraph, FSR4_GRAPH), "1");
        // Switching back to 864p removes stale DM_OPMODE / DM_GRAPHICS_SCALE cleanly.
        var envBack864 = new ArrayList<>(env720);
        apply(envBack864, Map.of(OUTPUT_PROFILE, "864p", RENDER_SCALE, "83"));
        expect(value(envBack864, OPMODE), null);
        expect(value(envBack864, GRAPHICS_SCALE), null);
        expect(value(envBack864, RENDER_SCALE), "83");
        expect(value(envBack864, OUTPUT_PROFILE), null);
        // Automatic mode leaves legacy env untouched.
        var envAuto = new ArrayList<>(List.of(OPMODE + "=1", GRAPHICS_SCALE + "=2", MODE + "=5"));
        apply(envAuto, Map.of());
        expect(value(envAuto, OPMODE), "1");
        expect(value(envAuto, GRAPHICS_SCALE), "2");
        expect(updateBackend(null, "[dm] [vk] FSR4 NPU inference: 640x360 -> internal 1280x720 -> output 1280x720 preset=ultraperf slot=1 htp=1.19 ms [graph=p26-720 native=1:1]"), Backend.FSR4);

        // Verify CAND95-RE RE Engine Mobile selector (Original / Optimized / Performance) and independence.
        expect(List.of(RE_PROFILES), List.of("0", "1", "2"));
        expect(List.of(KEYS).contains(RE_PROFILE), true);
        expect(uiFallback(RE_PROFILE), "0");
        expect(defaults(true).containsKey(RE_PROFILE), false);
        var envRePerf = new ArrayList<>(lines(defaults(true)));
        apply(envRePerf, Map.of(OUTPUT_PROFILE, "720p", RE_PROFILE, "2", RENDER_SCALE, "83"));
        expect(value(envRePerf, RE_PROFILE), "2");
        expect(value(envRePerf, OPMODE), "1");
        expect(value(envRePerf, GRAPHICS_SCALE), "2");
        expect(value(envRePerf, RENDER_SCALE), "83");
        var envReOrig = new ArrayList<>(envRePerf);
        apply(envReOrig, Map.of(RE_PROFILE, "0"));
        expect(value(envReOrig, RE_PROFILE), "0");

        // Verify optional ASTRA DRS switch (default OFF, Balanced=1, Combat=3, not emitted in defaults).
        expect(List.of(DRS_MODES), List.of("0", "1", "3"));
        expect(List.of(KEYS).contains(ASTRA_DRS), true);
        expect(uiFallback(ASTRA_DRS), "0");
        expect(defaults(true).containsKey(ASTRA_DRS), false);
        var envDrs = new ArrayList<>(lines(defaults(true)));
        apply(envDrs, Map.of(ASTRA_DRS, "1", FSR4_GRAPH, "1"));
        expect(value(envDrs, ASTRA_DRS), "1");
        apply(envDrs, Map.of(ASTRA_DRS, "3", FSR4_GRAPH, "1"));
        expect(value(envDrs, ASTRA_DRS), "3");
        apply(envDrs, Map.of(ASTRA_DRS, "0"));
        expect(value(envDrs, ASTRA_DRS), "0");

        System.out.println("Pragmata graphics, precedence, observed backend and battery telemetry PASS");
    }
}
