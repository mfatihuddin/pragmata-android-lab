package dev.nxnative.android;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/** The LAB title's managed settings. Raw overrides remain available in Automatic mode. */
final class PragmataGraphics {
    static final String TITLE = "0400C76024710000";
    static final String LAB = "dev.bananative.android.pragmata.lab";
    static final String OUTPUT_PROFILE = "PRG_OUTPUT_PROFILE";
    static final String RE_PROFILE = "DM_PRG_RE_PROFILE";
    static final String OPMODE = "DM_OPMODE";
    static final String GRAPHICS_SCALE = "DM_GRAPHICS_SCALE";
    static final String RENDER_SCALE = "DM_VK_RENDER_SCALE";
    static final String ASTRA_DRS = "DM_VK_ASTRA_DRS";
    static final String MODE = "DM_VK_DLSS";
    // Launcher-only presets. Numeric "3" retains the existing manual controls.
    static final String NEXT = "gsr2-next", CLASSIC = "gsr2-classic";
    static final String NEXT_LABEL = "GSR2 NEXT V5 (2-pass)", CLASSIC_LABEL = "GSR2 Classic (3-pass)";
    static final String POWER = "DM_VK_FSR4_POWER";
    static final String FSR4_GRAPH = "DM_VK_FSR4_GRAPH";
    static final String FSR4_OPT = "PRG_FSR4_OPT";
    static final String FSR4_ASYNC = "DM_VK_FSR4_ASYNC";
    static final String FSR4_ASYNC_COPY = "DM_VK_FSR4_ASYNC_COPY";
    static final String FSR4_CIVAC_THREADS = "DM_VK_FSR4_CIVAC_THREADS";
    static final String FSR4_CIVAC_OUT = "DM_VK_FSR4_CIVAC_OUT";
    static final String FSR4_BUS_MAX = "DM_VK_FSR4_BUS_MAX";
    static final String FSR4_SKIP_X0 = "DM_VK_FSR4_SKIP_X0";
    static final String FSR4_BATCH_BAR = "DM_VK_FSR4_BATCH_BAR";
    static final String CIVAC = "DM_VK_FSR4_CIVAC";
    static final String PRESENT = "DM_VK_PRESENT_SCALE";
    static final String GSR2_QUALITY = "DM_VK_GSR2_QUALITY";
    static final String RCAS_PRE = "DM_VK_DLSS_RCAS_PRE";
    static final String CLARITY = "DM_VK_GSR2_CLARITY";
    static final String SHARP = "DM_VK_DLSS_SHARP";
    static final String MARGIN = "DM_VK_IMG_WS_MARGIN";
    static final String RETURN = "DM_VK_IMG_RETURN";
    static final String WINDOW = "DM_VK_IMG_WS_FRAMES";
    static final String COOLDOWN = "DM_VK_PRUNE_COOLDOWN";
    static final String FEEDBACK = "DM_VK_PFB_CLEAR_FRAMES";
    static final String PIN = "DM_VK_THERMAL_PIN";
    static final String SPIN = "DM_VK_ENC_SPIN_THERMAL";
    static final String GW_OVERLAP = "DM_VK_GW_OVERLAP_INDEX";
    static final String DS_STORE = "DM_VK_DS_STORE_NONE";
    static final String STENCIL_UINT = "DM_VK_TEX_STENCIL_UINT";
    static final String MEMU_GATHER = "DM_VK_MEMU_GATHER_INDIRECT";
    static final String MEMU_ARENA_FIT = "DM_VK_MEMU_ARENA_FIT";
    static final String MEMU_SLIM_PRIMID = "DM_VK_MEMU_SLIM_PRIMID";
    static final String MEMU_INTERLEAVED_V4 = "DM_VK_MEMU_INTERLEAVED_V4";
    static final String MEMU_CS_VEC4 = "DM_VK_MEMU_CS_VEC4";
    static final String MEMU_ARENA_POLICY = "DM_VK_MEMU_ARENA_POLICY";
    static final String SPV_HOIST_IMG_SIZE = "DM_VK_SPV_HOIST_IMG_SIZE";
    static final String SPV_PQ_GUARD_SPLIT = "DM_VK_SPV_PQ_GUARD_SPLIT";
    static final String SPV_PQ_IDLE_CAP = "DM_VK_SPV_PQ_IDLE_CAP";
    static final String EXEC_SLOTS = "DM_VK_EXEC_SLOTS";
    static final String TEX_TABLE_RUNS = "DM_VK_TEX_TABLE_RUNS";
    static final String TEX_BANDS_SMALL = "DM_VK_TEX_BANDS_SMALL";
    static final String TEX_POOL_LIFETIME = "DM_VK_TEX_POOL_LIFETIME";
    static final String BINDLESS_DESC_BUF = "DM_VK_BINDLESS_DESC_BUF";
    static final String MEMU_WAVE64 = "DM_VK_MEMU_WAVE64";
    static final String POOL_SET_GENERATIONS = "DM_VK_POOL_SET_GENERATIONS";
    static final String VRS = "DM_VK_VRS";
    static final String VRS_COARSE = "DM_VK_VRS_COARSE";
    static final String GSR2_HDR_HISTORY = "DM_VK_GSR2_HDR_HISTORY";
    static final String GSR2_HCR_EDGES = "DM_VK_GSR2_HCR_EDGES";
    static final String GSR2_CLEAN_HDR = "DM_VK_GSR2_CLEAN_HDR";
    static final String GSR2_FUSED = "DM_VK_GSR2_FUSED";
    static final String CUSTOM = "custom";
    static final String[] TOGGLES = {"0", "1"};
    static final String[] DRS_MODES = {"0", "1", "3"};
    static final String[] PQ_IDLE_CAPS = {"0", "128", "256", "512", "1024"};
    static final String[] EXEC_SLOT_COUNTS = {"8", "12", "16"};
    static final String[] POWERS = {"low", "balanced", "turbo", "burst"};
    static final String[] OUTPUT_PROFILES = {"864p", "720p"};
    static final String[] RE_PROFILES = {"0", "1", "2"};
    static final String[] RENDER_SCALES = {"100", "92", "83"};
    static final String[] FSR4_GRAPHS = {"0", "1", "3"};
    static final String[] FSR4_OPTS = {"off", "standard", "aggressive"};
    static final String[] GSR2_QUALITIES = {"0", "1", "2", "3"};
    static final String[] KEYS = {
        OUTPUT_PROFILE, RE_PROFILE, RENDER_SCALE, ASTRA_DRS, MODE, FSR4_GRAPH, FSR4_OPT, POWER, FSR4_ASYNC,
        GSR2_QUALITY, RCAS_PRE, PRESENT, CLARITY, SHARP,
        MARGIN, RETURN, WINDOW, COOLDOWN, FEEDBACK, PIN, SPIN,
        GW_OVERLAP, DS_STORE, STENCIL_UINT, MEMU_GATHER, MEMU_ARENA_FIT,
        MEMU_SLIM_PRIMID, MEMU_INTERLEAVED_V4, MEMU_CS_VEC4, MEMU_ARENA_POLICY, SPV_HOIST_IMG_SIZE,
        SPV_PQ_GUARD_SPLIT, SPV_PQ_IDLE_CAP, EXEC_SLOTS,
        TEX_TABLE_RUNS, TEX_BANDS_SMALL, TEX_POOL_LIFETIME, BINDLESS_DESC_BUF, MEMU_WAVE64,
        POOL_SET_GENERATIONS, VRS, GSR2_HDR_HISTORY, GSR2_HCR_EDGES, GSR2_CLEAN_HDR, GSR2_FUSED
    };

    private PragmataGraphics() {}

    static boolean enabled(String app, String title) { return LAB.equals(app) && TITLE.equals(title); }

    // Device scaling changes the swapchain extent. Leave it in the restart-only launcher menu.
    static boolean livePresentation(int choice) { return choice >= 0 && choice < DlssTune.SCREEN_DEVICE; }

    static String pref(String key) { return "pragmata_graphics_" + key; }

    static Map<String, String> defaults(boolean npu) {
        Map<String, String> result = new LinkedHashMap<>();
        result.put(MODE, npu ? "5" : "3");
        result.put(POWER, "balanced");
        result.put(PRESENT, "bicubic");
        result.put(CLARITY, "1");
        result.put(SHARP, "20");
        result.put(MARGIN, "1");
        result.put(RETURN, "1");
        result.put(WINDOW, "300");
        result.put(COOLDOWN, "15");
        result.put(FEEDBACK, "30");
        result.put(PIN, "1");
        result.put(SPIN, "1");
        result.put("DM_FG_CUT", "repeat");
        result.put("DM_VK_IMG_KEEP_GPU", "1");
        result.put("DM_VK_IMG_COLD_PRESSURE", "1");
        result.put("DM_VK_IMG_PRUNE_BATCH_IDS", "1");
        result.put("DM_VK_SCRATCH_PRESSURE_TRIM", "1");
        return result;
    }

    static String value(List<String> lines, String key) {
        String prefix = key + "=";
        String value = null;
        for (String line : lines) if (line.startsWith(prefix)) value = line.substring(prefix.length());
        return value;
    }

    // A saved selector owns the key. Until the player chooses, the game's
    // additional environment takes precedence over the legacy title file.
    static String renderScale(String selected, List<String> extra, List<String> title,
                              List<String> global, String advanced) {
        String[] choices = {selected, value(extra, RENDER_SCALE), value(title, RENDER_SCALE),
                            value(global, RENDER_SCALE), advanced};
        for (String choice : choices)
            for (String allowed : RENDER_SCALES)
                if (allowed.equals(choice)) return allowed;
        return RENDER_SCALES[0];
    }

    enum Source { DEFAULT, GLOBAL_ADVANCED, TITLE_ADVANCED, GLOBAL_FILE, EXTRA_ENV, TITLE_FILE }

    record Inherited(String value, Source source) {}

    static Inherited inherited(String key, String fallback, String[] advanced,
                               List<String> global, List<String> extra, List<String> title) {
        String fromTitle = value(title, key);
        if (fromTitle != null) return new Inherited(fromTitle, Source.TITLE_FILE);
        String fromExtra = value(extra, key);
        if (fromExtra != null) return new Inherited(fromExtra, Source.EXTRA_ENV);
        String fromGlobal = value(global, key);
        if (fromGlobal != null) return new Inherited(fromGlobal, Source.GLOBAL_FILE);
        if (advanced != null) return new Inherited(advanced[0], "game".equals(advanced[1]) ? Source.TITLE_ADVANCED : Source.GLOBAL_ADVANCED);
        return new Inherited(fallback, Source.DEFAULT);
    }

    static List<String> lines(Map<String, String> values) {
        List<String> result = new ArrayList<>();
        values.forEach((key, val) -> result.add(key + "=" + val));
        return result;
    }

    /** Default display fallback for UI-managed keys that are not emitted in defaults(). */
    static String uiFallback(String key) {
        if (OUTPUT_PROFILE.equals(key)) return OUTPUT_PROFILES[0];
        if (RE_PROFILE.equals(key)) return RE_PROFILES[0];
        if (FSR4_OPT.equals(key)) return "off";
        if (EXEC_SLOTS.equals(key)) return "8";
        if (ASTRA_DRS.equals(key) || FSR4_GRAPH.equals(key) || FSR4_ASYNC.equals(key) || FSR4_ASYNC_COPY.equals(key) ||
                GSR2_QUALITY.equals(key) || RCAS_PRE.equals(key) || GW_OVERLAP.equals(key) ||
                DS_STORE.equals(key) || STENCIL_UINT.equals(key) || MEMU_GATHER.equals(key) ||
                MEMU_ARENA_FIT.equals(key) || MEMU_SLIM_PRIMID.equals(key) || MEMU_INTERLEAVED_V4.equals(key) ||
                MEMU_CS_VEC4.equals(key) || MEMU_ARENA_POLICY.equals(key) || SPV_HOIST_IMG_SIZE.equals(key) ||
                SPV_PQ_GUARD_SPLIT.equals(key) || SPV_PQ_IDLE_CAP.equals(key) ||
                TEX_TABLE_RUNS.equals(key) || TEX_BANDS_SMALL.equals(key) || TEX_POOL_LIFETIME.equals(key) ||
                BINDLESS_DESC_BUF.equals(key) || MEMU_WAVE64.equals(key) || GSR2_HDR_HISTORY.equals(key) || GSR2_HCR_EDGES.equals(key) ||
                POOL_SET_GENERATIONS.equals(key) || VRS.equals(key) || VRS_COARSE.equals(key) ||
                GSR2_CLEAN_HDR.equals(key) || GSR2_FUSED.equals(key)) return "0";
        return null;
    }

    private static Map<String, String> fsr4Options(String profile) {
        if (!List.of(FSR4_OPTS).contains(profile)) return Map.of();
        boolean optimized = !"off".equals(profile);
        String running = optimized ? "1" : "0";
        return Map.of(FSR4_CIVAC_THREADS, optimized ? "2" : "1", FSR4_BUS_MAX, running,
                FSR4_SKIP_X0, running, FSR4_BATCH_BAR, running,
                FSR4_CIVAC_OUT, "aggressive".equals(profile) ? "0" : "1");
    }

    static String inheritedFsr4Options(Function<String, String> lookup) {
        Map<String, String> effective = new LinkedHashMap<>();
        fsr4Options("off").forEach((key, fallback) -> {
            String value = lookup.apply(key);
            effective.put(key, value == null ? fallback : value);
        });
        for (String profile : FSR4_OPTS) {
            if (effective.equals(fsr4Options(profile))) return profile;
        }
        return CUSTOM;
    }

    static String inheritedOutputProfile(Function<String, String> lookup) {
        String op = lookup.apply(OPMODE);
        String gs = lookup.apply(GRAPHICS_SCALE);
        if ((op == null || "1".equals(op)) && gs == null) return OUTPUT_PROFILES[0];
        if ("1".equals(op) && "2".equals(gs)) return OUTPUT_PROFILES[1];
        return CUSTOM;
    }

    /** Emit a single launch value for each setting the UI owns. */
    static void apply(List<String> env, Map<String, String> selected) {
        Map<String, String> overrides = new LinkedHashMap<>();
        boolean clearOutputScale = false;
        boolean native720 = false;
        for (Map.Entry<String, String> entry : selected.entrySet()) {
            String key = entry.getKey(), val = entry.getValue();
            if (OUTPUT_PROFILE.equals(key)) {
                if ("720p".equals(val)) {
                    overrides.put(OPMODE, "1");
                    overrides.put(GRAPHICS_SCALE, "2");
                    native720 = true;
                } else if ("864p".equals(val)) {
                    clearOutputScale = true;
                }
            } else if (FSR4_OPT.equals(key)) {
                overrides.putAll(fsr4Options(val));
            } else if (FSR4_ASYNC.equals(key)) {
                overrides.put(FSR4_ASYNC, val);
                overrides.put(FSR4_ASYNC_COPY, "1".equals(val) ? "1" : "0");
            } else if (VRS.equals(key)) {
                overrides.put(VRS, val);
                overrides.put(VRS_COARSE, "1".equals(val) ? "1" : "0");
            } else {
                overrides.put(key, val);
            }
        }
        // In native 720p output with FSR4, default to the matching 1280x720 P26 graph unless explicitly set.
        if (native720 && !overrides.containsKey(FSR4_GRAPH) && value(env, FSR4_GRAPH) == null) {
            String effMode = overrides.containsKey(MODE) ? overrides.get(MODE) : value(env, MODE);
            if ("5".equals(effMode)) overrides.put(FSR4_GRAPH, "3");
        }
        // Enforce mutual exclusion: generational descriptor sets require global Descriptor Buffer OFF.
        if ("1".equals(overrides.get(BINDLESS_DESC_BUF))) {
            overrides.put(POOL_SET_GENERATIONS, "0");
        } else if ("1".equals(overrides.get(POOL_SET_GENERATIONS))) {
            overrides.put(BINDLESS_DESC_BUF, "0");
        }
        // Resolve after all rows, before the shared override filter. Never persist over
        // manual tuning or the fallback profile used by FSR4.
        boolean next = NEXT.equals(selected.get(MODE));
        if (next || CLASSIC.equals(selected.get(MODE))) {
            overrides.put(MODE, "3");
            overrides.put(GSR2_QUALITY, next ? "1" : "0");
            overrides.put(GSR2_CLEAN_HDR, next ? "1" : "0");
            overrides.put(GSR2_FUSED, "1");
            overrides.put(SHARP, "0");
        }
        // Enforce GSR2 Fused Fast Path compatibility: requires DM_VK_DLSS_SHARP=0.
        if ("1".equals(overrides.get(GSR2_FUSED))) {
            String sharp = overrides.get(SHARP);
            if (sharp != null && !"0".equals(sharp)) {
                overrides.put(GSR2_FUSED, "0");
            } else {
                overrides.put(SHARP, "0");
            }
        }
        overrides.put(CIVAC, "1");
        final boolean stripScale = clearOutputScale;
        env.removeIf(line -> {
            int end = line.indexOf('=');
            if (end <= 0) return false;
            String k = line.substring(0, end);
            return overrides.containsKey(k) || (stripScale && (OPMODE.equals(k) || GRAPHICS_SCALE.equals(k)));
        });
        env.addAll(lines(overrides));
    }

    enum Backend {
        FSR4, GSR2, GSR2_NEXT, FSR1, FSR3, BILINEAR, NEAREST, FALLBACK_GSR2, FALLBACK_FSR1, FALLBACK_COPY
    }

    static Backend updateBackend(Backend previous, String line) {
        Backend next = event(line);
        if (next == null) return previous;
        if (previous == Backend.FALLBACK_GSR2 && (next == Backend.GSR2 || next == Backend.GSR2_NEXT)) return previous;
        if (previous == Backend.FALLBACK_FSR1 && next == Backend.FSR1) return previous;
        if (previous == Backend.FALLBACK_COPY && (next == Backend.BILINEAR || next == Backend.NEAREST)) return previous;
        return next;
    }

    private static Backend event(String line) {
        if (line.contains("FSR4 NPU inference:")) return Backend.FSR4;
        if (line.contains("FSR4 NPU fallback: rendered with Snapdragon GSR2")) return Backend.FALLBACK_GSR2;
        if (line.contains("FSR4 NPU fallback: rendered with FSR 1")) return Backend.FALLBACK_FSR1;
        if (line.contains("FSR4 NPU fallback: GSR2/FSR 1 unavailable")) return Backend.FALLBACK_COPY;
        if (line.contains("DLSS stand-in (GSR2-Next 2-pass")) return Backend.GSR2_NEXT;
        if (line.contains("DLSS stand-in (GSR2 3-pass")) return Backend.GSR2;
        if (line.contains("DLSS stand-in (FSR 1")) return Backend.FSR1;
        if (line.contains("FSR 3.1 evaluation:")) return Backend.FSR3;
        if (line.contains("DLSS stand-in (bilinear):")) return Backend.BILINEAR;
        if (line.contains("DLSS stand-in (nearest):")) return Backend.NEAREST;
        return null;
    }
}
