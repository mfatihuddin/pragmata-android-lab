package dev.nxnative.android;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Chords belong to a physical controller. The individual button map is stored separately. */
final class PadChordMap {
    static final int MAX_CHORDS = 8;
    private static final String PREFIX = "pad_chords/";

    record Chord(int first, int second, int buttons) {
        boolean uses(int key) { return key == first || key == second; }
    }

    private final List<Chord> chords = new ArrayList<>();

    List<Chord> chords() { return List.copyOf(chords); }
    boolean isEmpty() { return chords.isEmpty(); }

    Chord chordOf(int key) {
        for (Chord chord : chords) if (chord.uses(key)) return chord;
        return null;
    }

    // The hat and triggers may also arrive as axes. Back and Home keep their window shortcuts.
    static boolean sourceKey(int key) {
        return PadMap.sourceOfKey(key) >= 0 && key != 4 && key != 110 && key != 104 && key != 105 && (key < 19 || key > 23);
    }

    boolean add(int first, int second, int buttons) {
        int count = Integer.bitCount(buttons);
        if (!sourceKey(first) || !sourceKey(second) || first == second ||
                (buttons & ~0xffff) != 0 || count < 1 || count > 2 ||
                chordOf(first) != null || chordOf(second) != null || chords.size() >= MAX_CHORDS) return false;
        chords.add(new Chord(first, second, buttons));
        return true;
    }

    void remove(Chord chord) { chords.remove(chord); }

    static String sourceLabel(int key) {
        return switch (key) {
            case 106 -> "L3";
            case 107 -> "R3";
            default -> PadMap.label(PadMap.sourceOfKey(key));
        };
    }

    static String targetLabel(int button) {
        return button == 4 ? "L3" : button == 5 ? "R3" : PadMap.SWITCH_NAMES[button];
    }

    static PadChordMap parse(String spec) {
        PadChordMap map = new PadChordMap();
        for (String entry : spec.split(",")) {
            String[] sides = entry.split("=", -1);
            if (sides.length != 2) continue;
            String[] keys = sides[0].split("\\+", -1);
            String[] outputs = sides[1].split("\\+", -1);
            if (keys.length != 2 || outputs.length > 2) continue;
            int first = PadMap.switchButton(outputs[0].trim());
            int second = outputs.length == 2 ? PadMap.switchButton(outputs[1].trim()) : first;
            if (first < 0 || second < 0 || (outputs.length == 2 && first == second)) continue;
            map.add(PadMap.keyOfSource(PadMap.source(keys[0].trim())),
                    PadMap.keyOfSource(PadMap.source(keys[1].trim())), (1 << first) | (1 << second));
        }
        return map;
    }

    String spec() {
        StringBuilder spec = new StringBuilder();
        for (Chord chord : chords) {
            if (spec.length() != 0) spec.append(',');
            spec.append(PadMap.name(PadMap.sourceOfKey(chord.first()))).append('+')
                    .append(PadMap.name(PadMap.sourceOfKey(chord.second()))).append('=')
                    .append(outputs(chord.buttons(), false));
        }
        return spec.toString();
    }

    static String outputs(int buttons, boolean label) {
        StringBuilder text = new StringBuilder();
        for (int bits = buttons; bits != 0; bits &= bits - 1) {
            int button = Integer.numberOfTrailingZeros(bits);
            if (text.length() != 0) text.append(label ? " + " : "+");
            text.append(label ? targetLabel(button) : PadMap.SWITCH[button]);
        }
        return text.toString();
    }

    private static String prefix(String titleId) { return PREFIX + (titleId == null ? "default" : titleId) + "/"; }
    static String prefKey(String titleId, String descriptor) { return prefix(titleId) + descriptor; }

    /** An explicit empty per-game profile suppresses that controller's default. */
    static Map<String, PadChordMap> profiles(Map<String, ?> prefs, String titleId) {
        Map<String, PadChordMap> out = new HashMap<>();
        readProfiles(prefs, prefix(null), out);
        if (titleId != null) readProfiles(prefs, prefix(titleId), out);
        return Map.copyOf(out);
    }

    private static void readProfiles(Map<String, ?> prefs, String prefix, Map<String, PadChordMap> out) {
        for (var entry : prefs.entrySet()) {
            if (!entry.getKey().startsWith(prefix) || !(entry.getValue() instanceof String spec)) continue;
            String descriptor = entry.getKey().substring(prefix.length());
            if (descriptor.isEmpty()) continue;
            PadChordMap profile = parse(spec);
            if (profile.isEmpty()) out.remove(descriptor);
            else out.put(descriptor, profile);
        }
    }

    /** A descriptor shared by connected devices cannot identify either one safely. */
    static Map<Integer, PadChordMap> resolve(Map<String, PadChordMap> profiles, Map<Integer, String> devices) {
        Map<String, Integer> counts = new HashMap<>();
        for (String descriptor : devices.values()) counts.merge(descriptor, 1, Integer::sum);
        Map<Integer, PadChordMap> resolved = new HashMap<>();
        for (var entry : devices.entrySet()) {
            PadChordMap profile = profiles.get(entry.getValue());
            if (profile != null && counts.get(entry.getValue()) == 1) resolved.put(entry.getKey(), profile);
        }
        return resolved;
    }
}
