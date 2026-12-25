package dev.nxnative.android;

import android.content.Context;
import android.content.SharedPreferences;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Connects the title's managed preferences to the launcher and its existing run logs. */
final class PragmataSettings {
    private PragmataSettings() {}

    static boolean enabled(String title) { return PragmataGraphics.enabled(BuildConfig.APPLICATION_ID, title); }

    static void defaults(String title, List<String> env) {
        if (enabled(title)) env.addAll(PragmataGraphics.lines(PragmataGraphics.defaults(BuildConfig.NX_FSR4_NPU)));
    }

    static void apply(Context c, String title, List<String> env, List<String> advanced,
                      List<String> global, List<String> extra, List<String> titleEnv) {
        if (!enabled(title)) return;
        Map<String, String> chosen = new LinkedHashMap<>();
        SharedPreferences prefs = Prefs.of(c);
        for (String key : PragmataGraphics.KEYS) {
            String val = prefs.getString(Prefs.gameKey(PragmataGraphics.pref(key), title), null);
            if (val != null) chosen.put(key, val);
        }
        String key = PragmataGraphics.RENDER_SCALE;
        chosen.put(key, PragmataGraphics.renderScale(chosen.get(key), extra, titleEnv, global,
                PragmataGraphics.value(advanced, key)));
        PragmataGraphics.apply(env, chosen);
    }

    static void set(Context c, String title, String key, String value) {
        String name = Prefs.gameKey(PragmataGraphics.pref(key), title);
        SharedPreferences.Editor edit = Prefs.of(c).edit();
        if (value == null) edit.remove(name); else edit.putString(name, value);
        // Keep incompatible saved selections consistent immediately in the UI.
        if (PragmataGraphics.POOL_SET_GENERATIONS.equals(key) && "1".equals(value)) {
            edit.putString(Prefs.gameKey(PragmataGraphics.pref(PragmataGraphics.BINDLESS_DESC_BUF), title), "0");
        } else if (PragmataGraphics.BINDLESS_DESC_BUF.equals(key) && "1".equals(value)) {
            edit.putString(Prefs.gameKey(PragmataGraphics.pref(PragmataGraphics.POOL_SET_GENERATIONS), title), "0");
        } else if (PragmataGraphics.GSR2_FUSED.equals(key) && "1".equals(value)) {
            edit.putString(Prefs.gameKey(PragmataGraphics.pref(PragmataGraphics.SHARP), title), "0");
        } else if (PragmataGraphics.SHARP.equals(key) && value != null && !"0".equals(value)) {
            edit.putString(Prefs.gameKey(PragmataGraphics.pref(PragmataGraphics.GSR2_FUSED), title), "0");
        }
        edit.commit();   // Play may start the host in another process immediately after this dialog.
    }

    static final class RowValues {
        private final String title;
        private final SharedPreferences prefs;
        private final Map<String, String[]> advanced;
        private final List<String> globalEnv, extraEnv, titleEnv;
        private final Map<String, String> defaults = PragmataGraphics.defaults(BuildConfig.NX_FSR4_NPU);

        RowValues(Context c, String title) {
            this.title = title;
            prefs = Prefs.of(c);
            File files = c.getExternalFilesDir(null);
            advanced = AdvancedSettings.active(c, title, GameActivity.PROTECTED);
            globalEnv = GameActivity.quietEnv(new File(files, "env.txt"));
            extraEnv = GameActivity.envLines(Prefs.gameEnv(c, title));
            titleEnv = GameActivity.quietEnv(new File(files, "env-" + title + ".txt"));
        }

        String selected(String key) { return prefs.getString(Prefs.gameKey(PragmataGraphics.pref(key), title), null); }

        private PragmataGraphics.Inherited inherited(String key) {
            String fb = defaults.get(key);
            if (fb == null) fb = PragmataGraphics.uiFallback(key);
            return PragmataGraphics.inherited(key, fb, advanced.get(key), globalEnv, extraEnv, titleEnv);
        }

        boolean p26Native720() {
            if (!"5".equals(effective(PragmataGraphics.MODE))) return false;
            String key = PragmataGraphics.FSR4_GRAPH;
            String graph = selected(key);
            if (graph == null) {
                PragmataGraphics.Inherited fallback = inherited(key);
                // Mirror the launcher's implicit P26-720 only for an explicit 720p output.
                if (fallback.source() == PragmataGraphics.Source.DEFAULT)
                    return "720p".equals(selected(PragmataGraphics.OUTPUT_PROFILE));
                graph = fallback.value();
            }
            return "3".equals(graph) || "720".equals(graph) || "p26-720".equals(graph);
        }

        boolean p26Output864() {
            if (!"5".equals(effective(PragmataGraphics.MODE))) return false;
            if ("720p".equals(effective(PragmataGraphics.OUTPUT_PROFILE))) return false;
            String graph = effective(PragmataGraphics.FSR4_GRAPH);
            return "1".equals(graph) || "1080".equals(graph) || "p26-1080".equals(graph);
        }

        String renderScale() {
            String key = PragmataGraphics.RENDER_SCALE;
            String[] advancedValue = advanced.get(key);
            return PragmataGraphics.renderScale(selected(key), extraEnv, titleEnv, globalEnv,
                    advancedValue == null ? null : advancedValue[0]);
        }

        String automatic(String key) {
            if (PragmataGraphics.OUTPUT_PROFILE.equals(key))
                return PragmataGraphics.inheritedOutputProfile(option -> inherited(option).value());
            if (PragmataGraphics.FSR4_OPT.equals(key))
                return PragmataGraphics.inheritedFsr4Options(option -> inherited(option).value());
            if (PragmataGraphics.FSR4_ASYNC.equals(key)) {
                String async = inherited(key).value();
                String copy = inherited(PragmataGraphics.FSR4_ASYNC_COPY).value();
                if ("1".equals(async) && !"1".equals(copy)) return PragmataGraphics.CUSTOM;
                return async;
            }
            if (PragmataGraphics.VRS.equals(key)) {
                String vrs = inherited(key).value();
                String coarse = inherited(PragmataGraphics.VRS_COARSE).value();
                if ("1".equals(vrs) && !"1".equals(coarse)) return PragmataGraphics.CUSTOM;
                return vrs;
            }
            return inherited(key).value();
        }

        String effective(String key) {
            String value = selected(key);
            return value == null ? automatic(key) : value;
        }

        String source(String key) {
            switch (inherited(key).source()) {
                case TITLE_FILE: return "env-" + title + ".txt";
                case EXTRA_ENV: return Tx.s(R.string.game_extra_environment);
                case GLOBAL_FILE: return "env.txt";
                case TITLE_ADVANCED: return Tx.s(R.string.prg_advanced_game);
                case GLOBAL_ADVANCED: return Tx.s(R.string.prg_advanced_global);
                default: return null;
            }
        }
    }

    static void livePresentationRow(GameActivity playing, String title, android.widget.LinearLayout box) {
        if (!playing.livePresentationScale()) return;
        String name = Tx.s(R.string.prg_presentation);
        String[] names = java.util.Arrays.copyOf(Tx.arr(R.array.arr_screen_scale), DlssTune.SCREEN_DEVICE);
        android.widget.Button button = new android.widget.Button(playing);
        Runnable label = () -> {
            String value = new RowValues(playing, title).effective(PragmataGraphics.PRESENT);
            int index = java.util.Arrays.asList(DlssTune.SCREEN_KEYS).indexOf(value);
            String scale = index >= 0 ? Tx.arr(R.array.arr_screen_scale)[index] : value;
            button.setText(Tx.s(R.string.prg_presentation_value, name, scale));
        };
        button.setOnClickListener(v -> {
            String value = new RowValues(playing, title).effective(PragmataGraphics.PRESENT);
            int current = java.util.Arrays.asList(DlssTune.SCREEN_KEYS).indexOf(value);
            new PadFocus.Builder(playing).setTitle(name)
                    .setSingleChoiceItems(names, PragmataGraphics.livePresentation(current) ? current : -1, (dialog, choice) -> {
                        set(playing, title, PragmataGraphics.PRESENT, DlssTune.SCREEN_KEYS[choice]);
                        if (!playing.livePresentationScale(choice)) {
                            android.widget.Toast.makeText(playing, Tx.s(R.string.game_applies_at_the_next_start), android.widget.Toast.LENGTH_SHORT).show();
                        }
                        label.run();
                        dialog.dismiss();
                    }).setNegativeButton(Tx.s(R.string.common_cancel), null).show();
        });
        label.run();
        box.addView(button);
    }

    static String backend(File log) {
        if (log == null) return Tx.s(R.string.prg_backend_unknown);
        PragmataGraphics.Backend state = null;
        // Polling or a new native status channel is unnecessary. Look at the recent log when opening the panel.
        try (RandomAccessFile in = new RandomAccessFile(log, "r")) {
            long start = Math.max(0, in.length() - 512 * 1024);
            in.seek(start);
            if (start > 0) in.readLine();
            String line;
            while ((line = in.readLine()) != null) state = PragmataGraphics.updateBackend(state, line);
        } catch (IOException | SecurityException ignored) {}
        if (state == null) return Tx.s(R.string.prg_backend_unknown);
        switch (state) {
            case FSR4: return Tx.s(R.string.prg_fsr4);
            case GSR2: return PragmataGraphics.CLASSIC_LABEL;
            case GSR2_NEXT: return PragmataGraphics.NEXT_LABEL;
            case FSR1: return "FSR 1";
            case FSR3: return "FSR 3.1";
            case BILINEAR: return Tx.s(R.string.prg_bilinear);
            case NEAREST: return Tx.s(R.string.prg_nearest);
            case FALLBACK_GSR2: return Tx.s(R.string.prg_fallback, Tx.s(R.string.prg_gsr2));
            case FALLBACK_FSR1: return Tx.s(R.string.prg_fallback, "FSR 1");
            case FALLBACK_COPY: return Tx.s(R.string.prg_fallback_copy);
            default: return Tx.s(R.string.prg_backend_unknown);
        }
    }
}
