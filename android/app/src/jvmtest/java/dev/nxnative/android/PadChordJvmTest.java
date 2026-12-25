package dev.nxnative.android;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public final class PadChordJvmTest {
    private static final int SELECT = 109, R3 = 107, OL = 1 << 4, OR = 1 << 5;
    private static final String SPEC = "BUTTON_SELECT+BUTTON_THUMBR=LS+RS";
    private static final int PAD = 14, GAMESIR = 15;

    private static void check(boolean pass, String name) { if (!pass) throw new AssertionError(name); }

    private static final class Run implements PadChordInput.Sink {
        final List<String> events = new ArrayList<>();
        final PadChordInput input = new PadChordInput(this);
        Map<Integer, PadChordMap> devices = Map.of(PAD, PadChordMap.parse(SPEC));

        @Override public void key(int device, int key, boolean down) { events.add(device + ":key:" + key + ":" + down); }
        @Override public void chord(int device, int buttons) { events.add(device + ":chord:" + buttons); }

        void event(int device, int code, boolean down, int repeat, boolean canceled, long start, long now) {
            PadChordMap profile = devices.get(device);
            PadChordMap.Chord chord = profile == null ? null : profile.chordOf(code);
            if (chord != null) input.key(device, chord, code, down, repeat, canceled, start, now);
            else key(device, code, down);
        }

        void down(int code, long when) { event(PAD, code, true, 0, false, when, when); }
        void up(int code, long start, long when) { event(PAD, code, false, 0, false, start, when); }
        void expect(String... wanted) {
            check(events.equals(List.of(wanted)), "expected " + List.of(wanted) + " but got " + events);
            events.clear();
        }
    }

    private static void profiles() {
        PadChordMap both = PadChordMap.parse(SPEC);
        check(both.spec().equals(SPEC) && both.chordOf(SELECT).buttons() == (OL | OR), "two outputs survive roundtrip");
        PadChordMap one = PadChordMap.parse("BUTTON_16+SCANCODE_704=PLUS");
        check(one.spec().equals("BUTTON_16+SCANCODE_704=PLUS") && one.chordOf(203).buttons() == 1024, "one output and extra/raw keys");
        check(!one.add(203, 106, OL) && !one.add(106, 106, OL) && !one.add(104, 107, OL), "overlap, self-pair and axis alias refused");
        check(!one.add(106, R3, 0) && !one.add(106, R3, 7) && !one.add(106, R3, 1 << 17), "only one or two valid outputs");
        check(PadChordMap.parse("BUTTON_A+BUTTON_B=A+A,BUTTON_A+BUTTON_B=NONE").isEmpty(), "invalid outputs ignored");
        check(PadChordMap.profiles(Map.of(), "game").isEmpty(), "off on a clean install");
        Map<String, String> prefs = Map.of(PadChordMap.prefKey(null, "generic"), SPEC,
                PadChordMap.prefKey("game", "generic"), "", PadChordMap.prefKey("other", "gamesir"), "BUTTON_A+BUTTON_B=PLUS");
        check(PadChordMap.profiles(prefs, "game").isEmpty(), "an empty game override disables only this controller");
        Map<String, PadChordMap> inherited = PadChordMap.profiles(prefs, "later");
        check(PadChordMap.resolve(inherited, Map.of(PAD, "generic", GAMESIR, "gamesir")).keySet().equals(java.util.Set.of(PAD)),
                "GameSir does not inherit generic's profile");
        check(PadChordMap.resolve(inherited, Map.of(PAD, "generic", GAMESIR, "generic")).isEmpty(), "ambiguous identity uses ordinary input");
        check(PadChordMap.resolve(inherited, Map.of(99, "generic")).containsKey(99), "persistent descriptor follows new Bluetooth id");
        check(PadChordMap.profiles(prefs, "other").get("gamesir").chordOf(96).buttons() == 1024,
                "other game and controller have their own profile");
    }

    private static void orderAndRelease(int first, int second) {
        Run r = new Run();
        r.down(first, 1);
        check(r.input.advance(1) == 141, "first key is deferred");
        r.expect();
        r.down(second, 70);
        r.expect("14:chord:48");
        r.event(PAD, second, true, 5, false, 70, 80);
        r.input.advance(300);
        r.expect();
        r.up(second, 71, 302);  // A late up from another gesture must not break the chord.
        r.expect();
        r.up(second, 70, 310);
        r.expect("14:chord:0");
        r.down(second, 320);
        r.up(first, 1, 350);
        r.up(second, 320, 370);
        r.expect();
        check(r.input.advance(500) == -1, "no single fires after either release order");
    }

    private static void singlesAndDifferentDevices() {
        Run r = new Run();
        r.down(SELECT, 1);
        r.event(GAMESIR, R3, true, 0, false, 10, 10);
        r.expect("15:key:107:true");   // No chord, no extra timer and no change of assignment for GameSir.
        r.event(GAMESIR, R3, false, 0, false, 10, 20);
        r.up(SELECT, 1, 30);
        r.expect("15:key:107:false", "14:key:109:true", "14:key:109:false");
        r.down(R3, 100);
        check(r.input.advance(239) == 240, "still in recognition window");
        r.expect();
        check(r.input.advance(240) == -1, "the hold leaves the timer");
        r.expect("14:key:107:true");
        r.down(SELECT, 260);
        r.input.advance(400);
        r.expect("14:key:109:true");  // A late second press cannot retract a single already published.
        r.up(R3, 100, 410);
        r.up(SELECT, 260, 420);
        r.expect("14:key:107:false", "14:key:109:false");

        r.devices = Map.of(PAD, PadChordMap.parse(SPEC), GAMESIR, PadChordMap.parse(SPEC));
        r.down(SELECT, 500);
        r.event(GAMESIR, R3, true, 0, false, 520, 520);
        r.expect();
        r.up(SELECT, 500, 530);
        r.event(GAMESIR, R3, false, 0, false, 520, 535);
        r.expect("14:key:109:true", "14:key:109:false", "15:key:107:true", "15:key:107:false");
    }

    private static void cancelAndClear() {
        Run r = new Run();
        r.down(SELECT, 1);
        r.event(PAD, SELECT, false, 0, true, 1, 5);
        r.input.advance(200);
        r.expect();
        r.down(R3, 300);
        r.down(SELECT, 320);
        r.expect("14:chord:48");
        r.event(PAD, SELECT, false, 0, true, 320, 325);
        r.up(R3, 300, 340);
        r.expect("14:chord:0");
        r.down(R3, 500);
        r.down(SELECT, 520);
        r.expect("14:chord:48");
        r.input.clear();
        r.expect("14:chord:0");
        r.event(PAD, R3, true, 2, false, 500, 550);
        r.up(R3, 500, 570);
        r.up(SELECT, 520, 580);
        r.input.advance(1000);
        r.expect();
        r.down(SELECT, 1100);
        r.input.clear();
        check(r.input.advance(2000) == -1, "no stale timer when panel or focus clears input");
        r.expect();
        r.down(SELECT, 2100);
        r.input.removed(PAD); // Native device removal neutralizes the pad.
        r.up(SELECT, 2100, 2300);
        check(r.input.advance(2400) == -1, "no stale event from the disconnected controller");
        r.expect();
    }

    private static void sharedOutput() {
        Run r = new Run();
        r.devices = Map.of(PAD, PadChordMap.parse(SPEC + ",BUTTON_A+BUTTON_B=RS,BUTTON_X+BUTTON_Y=LS+RS"));
        r.down(SELECT, 10);
        r.down(R3, 30);
        r.expect("14:chord:48");
        r.down(96, 45);
        r.down(97, 55);
        r.expect();  // R3 is already held by the other combination.
        r.up(R3, 30, 70);
        r.expect("14:chord:32");
        r.up(97, 55, 80);
        r.expect("14:chord:0");
        r.down(99, 100);
        r.down(100, 120);
        r.expect("14:chord:48");
        r.input.clear(PAD);
        r.expect("14:chord:0");
    }

    public static void main(String[] args) {
        profiles();
        orderAndRelease(SELECT, R3);
        orderAndRelease(R3, SELECT);
        singlesAndDifferentDevices();
        cancelAndClear();
        sharedOutput();
        System.out.println("ok");
    }
}
