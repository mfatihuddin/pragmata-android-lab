package dev.nxnative.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.IntConsumer;

/**
 * The Button mapping editor (PadMap): a row per Switch button with the controller button that presses it; a tap waits for a press on the controller ("press a
 * button") and puts that button there, swapping with the one it replaces. Save stores the map (DM_PAD_MAP for the next start), Reset to default drops it.
 * Settings has the default for every game; a game's own (Game settings) wins. The on-screen controls are not changed.
 */
final class PadMapUi {
    private PadMapUi() {}

    /** Settings › Button mapping: the default of every game */
    static void forDefault(Activity a, Runnable done) {
        edit(a, null, Tx.s(R.string.common_button_mapping), Tx.s(R.string.game_for_every_game_without_its), Prefs.padMap(a), Prefs.xboxButtons(a) == 2 ? 2 : 0,
                spec -> { Prefs.padMapDefault(a, spec); done.run(); }, Tx.s(R.string.game_reset_to_default), () -> { Prefs.padMapDefault(a, ""); done.run(); });
    }

    /** Game settings › Button mapping: this game's own; Reset follows Settings again */
    static void forGame(Activity a, Game g, Runnable done) {
        String id = g.titleId;
        edit(a, id, Tx.s(R.string.game_title_for, Tx.s(R.string.common_button_mapping), g.name), Tx.s(R.string.game_mapping_for_game_only, g.name), Prefs.padMap(a, id),
                Prefs.xboxButtons(a, id) == 2 ? 2 : 0, spec -> { Prefs.padMap(a, id, spec); done.run(); }, Tx.s(R.string.game_reset_to_default), () -> { Prefs.padMap(a, id, null); done.run(); });
    }

    /** The value a settings row shows */
    static String label(Activity a, String titleId) {
        if (titleId == null) return PadMap.summary(Prefs.padMap(a));
        return PadMap.gameLabel(Prefs.ownPadMap(a, titleId), Prefs.padMap(a, titleId));
    }

    private static void edit(Activity a, String titleId, String title, String note, String spec, int labelled, Consumer<String> save, String resetName, Runnable reset) {
        PadMap m = PadMap.parse(spec, labelled);
        PadCapture capture = new PadCapture();
        LinearLayout box = new LinearLayout(a);
        box.setOrientation(LinearLayout.VERTICAL);
        box.addView(Ui.small(a, note + " " + Tx.s(R.string.game_tap_a_switch_button)));
        Ui.add(box, new Ui.Setting(a, "🎮", Tx.s(R.string.pad_chords), v -> chordProfiles(a, titleId, capture)).chevron(a).view, 0);
        Ui.Setting[] rows = new Ui.Setting[PadMap.SWITCH.length];
        Runnable refresh = () -> { for (int sw : PadMap.EDIT_ORDER) rows[sw].value(Tx.s(R.string.game_controller_colon, m.pressedBy(sw))); };
        for (int sw : PadMap.EDIT_ORDER) {
            String button = PadMap.SWITCH_NAMES[sw];
            rows[sw] = new Ui.Setting(a, "🎮", Tx.s(R.string.game_switch_button, button),
                    v -> capture(a, Tx.s(R.string.game_switch_button, button), Tx.s(R.string.game_press_button_for_switch, button),
                            capture, null, key -> { m.assign(PadMap.sourceOfKey(key), sw); refresh.run(); })).chevron(a);
            Ui.add(box, rows[sw].view, 0);
        }
        refresh.run();
        AlertDialog editor = Ui.sheet(a, title, box).setPositiveButton(Tx.s(R.string.game_save), (x, w) -> save.accept(m.edited() ? m.spec() : ""))
                .setNeutralButton(resetName, (x, w) -> reset.run()).setNegativeButton(Tx.s(R.string.common_cancel), null).create();
        guardCaptureTail(editor, capture);
        editor.show();
        if (editor.getWindow() != null) PadFocus.watch(editor.getWindow());
    }

    private static void guardCaptureTail(AlertDialog dialog, PadCapture capture) {
        dialog.setOnKeyListener((x, code, e) -> {
            if (controllerKey(e) && capture.tail(e.getDeviceId(), key(e), e.getDownTime())) return true;
            if (!PadFocus.isBack(code)) return false;
            if (e.getAction() == KeyEvent.ACTION_UP && !e.isCanceled()) x.cancel();
            return true;
        });
    }

    static List<InputDevice> chordDevices() {
        List<InputDevice> devices = new ArrayList<>();
        for (int id : InputDevice.getDeviceIds()) {
            InputDevice device = InputDevice.getDevice(id);
            if (GameActivity.gamepadLike(device) && !device.getDescriptor().isEmpty()) devices.add(device);
        }
        return devices;
    }

    private static void chordProfiles(Activity a, String titleId, PadCapture capture) {
        List<InputDevice> devices = chordDevices();
        String title = Tx.s(R.string.pad_chords);
        if (devices.isEmpty()) {
            new PadFocus.Builder(a).setTitle(title).setMessage(Tx.s(R.string.pad_chord_connect))
                    .setPositiveButton(android.R.string.ok, null).show();
            return;
        }
        HashSet<String> descriptors = new HashSet<>(), ambiguous = new HashSet<>();
        String[] names = new String[devices.size()];
        for (int i = 0; i < names.length; i++) {
            InputDevice device = devices.get(i);
            if (!descriptors.add(device.getDescriptor())) ambiguous.add(device.getDescriptor());
            names[i] = device.getName();
        }
        new PadFocus.Builder(a).setTitle(Tx.s(R.string.pad_chord_choose_device))
                .setItems(names, (dialog, i) -> {
                    InputDevice device = devices.get(i);
                    if (ambiguous.contains(device.getDescriptor())) {
                        Toast.makeText(a, Tx.s(R.string.pad_chord_ambiguous_device), Toast.LENGTH_LONG).show();
                    } else {
                        editChords(a, titleId, device, capture);
                    }
                }).setNegativeButton(Tx.s(R.string.common_cancel), null).show();
    }

    private static void editChords(Activity a, String titleId, InputDevice device, PadCapture capture) {
        PadChordMap map = PadChordMap.parse(Prefs.padChordSpec(a, titleId, device.getDescriptor()));
        LinearLayout box = new LinearLayout(a);
        box.setOrientation(LinearLayout.VERTICAL);
        box.addView(Ui.small(a, Tx.s(R.string.pad_chord_help)));
        LinearLayout rows = new LinearLayout(a);
        rows.setOrientation(LinearLayout.VERTICAL);
        box.addView(rows);
        renderChords(a, device, capture, map, rows);
        AlertDialog.Builder builder = Ui.sheet(a, device.getName(), box)
                .setPositiveButton(Tx.s(R.string.game_save), (x, w) -> Prefs.padChordSpec(a, titleId, device.getDescriptor(), map.spec()))
                .setNegativeButton(Tx.s(R.string.common_cancel), null);
        if (titleId != null) {
            builder.setNeutralButton(Tx.s(R.string.pad_chord_use_default),
                    (x, w) -> Prefs.padChordSpec(a, titleId, device.getDescriptor(), null));
        }
        AlertDialog dialog = builder.create();
        guardCaptureTail(dialog, capture);
        dialog.show();
        if (dialog.getWindow() != null) PadFocus.watch(dialog.getWindow());
    }

    private static void renderChords(Activity a, InputDevice device, PadCapture capture, PadChordMap map, LinearLayout rows) {
        rows.removeAllViews();
        Runnable refresh = () -> renderChords(a, device, capture, map, rows);
        for (PadChordMap.Chord chord : map.chords()) {
            String title = PadChordMap.sourceLabel(chord.first()) + " + " + PadChordMap.sourceLabel(chord.second());
            Ui.Setting row = new Ui.Setting(a, "🎮", title, v -> new PadFocus.Builder(a).setTitle(title)
                    .setPositiveButton(Tx.s(R.string.pad_chord_edit_targets), (x, w) ->
                            chooseTargets(a, capture, chord.buttons(), buttons -> {
                                map.remove(chord);
                                map.add(chord.first(), chord.second(), buttons);
                                refresh.run();
                            }))
                    .setNeutralButton(Tx.s(R.string.common_remove), (x, w) -> { map.remove(chord); refresh.run(); })
                    .setNegativeButton(Tx.s(R.string.common_cancel), null).show()).chevron(a);
            Ui.add(rows, row.value(PadChordMap.outputs(chord.buttons(), true)).view, 0);
        }
        if (map.chords().size() < PadChordMap.MAX_CHORDS) {
            String title = Tx.s(R.string.pad_chord_add);
            Ui.add(rows, new Ui.Setting(a, "➕", title, v ->
                    capture(a, title, Tx.s(R.string.pad_chord_press_first), capture, device, first ->
                            capture(a, title, Tx.s(R.string.pad_chord_press_second), capture, device, second -> {
                                if (first == second || map.chordOf(first) != null || map.chordOf(second) != null) {
                                    Toast.makeText(a, Tx.s(R.string.pad_chord_conflict), Toast.LENGTH_LONG).show();
                                    return;
                                }
                                chooseTargets(a, capture, 0, buttons -> { map.add(first, second, buttons); refresh.run(); });
                            }))).chevron(a).view, 0);
        }
    }

    private static void chooseTargets(Activity a, PadCapture capture, int initial, IntConsumer picked) {
        String[] names = new String[PadMap.EDIT_ORDER.length];
        boolean[] checked = new boolean[names.length];
        for (int i = 0; i < names.length; i++) {
            int button = PadMap.EDIT_ORDER[i];
            names[i] = PadChordMap.targetLabel(button);
            checked[i] = (initial & (1 << button)) != 0;
        }
        int[] selected = {initial};
        AlertDialog dialog = new PadFocus.Builder(a).setTitle(Tx.s(R.string.pad_chord_choose_targets))
                .setMultiChoiceItems(names, checked, (x, i, on) -> {
                    int bit = 1 << PadMap.EDIT_ORDER[i];
                    AlertDialog d = (AlertDialog) x;
                    if (on && Integer.bitCount(selected[0]) == 2) {
                        d.getListView().setItemChecked(i, false);
                        checked[i] = false;
                    } else if (on) selected[0] |= bit;
                    else selected[0] &= ~bit;
                    d.getButton(AlertDialog.BUTTON_POSITIVE).setEnabled(selected[0] != 0);
                })
                .setPositiveButton(android.R.string.ok, (x, w) -> picked.accept(selected[0]))
                .setNegativeButton(Tx.s(R.string.common_cancel), null).create();
        guardCaptureTail(dialog, capture);
        dialog.show();
        dialog.getListView().setSelector(PadFocus.frame(a));
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setEnabled(initial != 0);
    }

    /** Waits for one controller button (a key, an analog trigger past half way, or the hat) and hands its source on; Back or Cancel ends it */
    static boolean controllerKey(KeyEvent event) {
        InputDevice device = event.getDevice();
        if (device != null && device.isVirtual()) return false;
        return event.isFromSource(InputDevice.SOURCE_GAMEPAD) || event.isFromSource(InputDevice.SOURCE_JOYSTICK)
                || GameActivity.gamepadLike(device);
    }

    static int key(KeyEvent event) { return PadMap.eventKey(event.getKeyCode(), event.getScanCode()); }

    private static void capture(Activity a, String title, String prompt, PadCapture capture, InputDevice device, IntConsumer picked) {
        capture.begin();
        FrameLayout f = new FrameLayout(a);
        TextView t = Ui.small(a, prompt);
        t.setTextSize(16);
        f.addView(t);
        f.setFocusable(true);
        f.setFocusableInTouchMode(true);
        AlertDialog d = Ui.sheet(a, title, f).setNegativeButton(Tx.s(R.string.common_cancel), null).create();
        boolean[] done = {false};
        IntConsumer take = key -> {
            if (done[0] || PadMap.sourceOfKey(key) < 0 || (device != null && !PadChordMap.sourceKey(key))) return;
            done[0] = true;
            d.dismiss();
            picked.accept(key);
        };
        d.setOnKeyListener((x, code, e) -> {   // before the dialog's views: the D-pad would move the focus, B would close it
            if (!controllerKey(e)) return false;   // Phone Back and keyboard navigation retain their normal handling.
            if (device != null && e.getDeviceId() != device.getId()) return true;
            int key = capture.key(e.getDeviceId(), key(e), e.getAction() == KeyEvent.ACTION_DOWN,
                    e.getAction() == KeyEvent.ACTION_UP, e.getRepeatCount(), e.isCanceled(), e.getDownTime());
            take.accept(key);
            return true;
        });
        f.setOnGenericMotionListener((v, e) -> {
            if ((e.getSource() & InputDevice.SOURCE_JOYSTICK) != InputDevice.SOURCE_JOYSTICK || e.getAction() != MotionEvent.ACTION_MOVE) return false;
            if (device != null) return true;
            int key = capture.motion(e.getDeviceId(),
                    Math.max(e.getAxisValue(MotionEvent.AXIS_LTRIGGER), e.getAxisValue(MotionEvent.AXIS_BRAKE)),
                    Math.max(e.getAxisValue(MotionEvent.AXIS_RTRIGGER), e.getAxisValue(MotionEvent.AXIS_GAS)),
                    e.getAxisValue(MotionEvent.AXIS_HAT_X), e.getAxisValue(MotionEvent.AXIS_HAT_Y));
            take.accept(key);
            return true;
        });
        d.setOnShowListener(x -> f.requestFocus());
        d.show();
    }
}
