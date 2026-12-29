package tinydroid;

import android.graphics.Rect;
import android.text.InputType;
import android.text.method.PasswordTransformationMethod;
import android.util.Log;
import android.view.*;
import android.widget.TextView;

/** Prints what is on the screen, for the script command "views". Whoever asks has been asked himself first: core/src/robot.rs */
final class Look {
    private static final int AI_MAX_ELEMENTS = 120;
    private static final int AI_MAX_CHARS = 16000;

    static void aiViews(String unused) {
        StringBuilder s = new StringBuilder();
        int[] next = { 0 };
        WindowManagerGlobal g = WindowManagerGlobal.getInstance();
        for (String n : g.getViewRootNames()) {
            if (s.length() >= AI_MAX_CHARS || next[0] >= AI_MAX_ELEMENTS) break;
            aiTree(g.getRootView(n), 0, next, s);
        }
        Sys.host("ai-view " + s);
    }

    private static void aiTree(View v, int depth, int[] next, StringBuilder s) {
        if (v == null || depth > 50 || next[0] >= AI_MAX_ELEMENTS || s.length() >= AI_MAX_CHARS || v.getVisibility() != View.VISIBLE || v.getAlpha() == 0) return;
        Rect r = new Rect();
        if (!v.getGlobalVisibleRect(r) || r.isEmpty()) return;
        String label = "";
        boolean password = false;
        if (v instanceof TextView) {
            TextView t = (TextView) v;
            int variation = t.getInputType() & 0xff0;
            password = t.getTransformationMethod() instanceof PasswordTransformationMethod
                    || variation == InputType.TYPE_TEXT_VARIATION_PASSWORD
                    || variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
                    || variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD
                    || variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD;
            if (!password) label = aiSafe(t.getText());
        }
        if (label.isEmpty() && v.getContentDescription() != null) label = aiSafe(v.getContentDescription());
        String role = v.getClass().getSimpleName();
        if (role.isEmpty()) role = "View";
        aiAdd(r, role, label, v.isEnabled(), v.isClickable(), v.isLongClickable(), v.isFocusable(), v.isSelected(), password, next, s);

        android.view.accessibility.AccessibilityNodeProvider p = v.getAccessibilityNodeProvider();
        if (p != null && next[0] < AI_MAX_ELEMENTS) aiNode(p, android.view.accessibility.AccessibilityNodeProvider.HOST_VIEW_ID, 0, next, s);
        if (v instanceof ViewGroup) {
            ViewGroup group = (ViewGroup) v;
            for (int i = 0; i < group.getChildCount() && next[0] < AI_MAX_ELEMENTS && s.length() < AI_MAX_CHARS; i++) aiTree(group.getChildAt(i), depth + 1, next, s);
        }
    }

    private static void aiNode(android.view.accessibility.AccessibilityNodeProvider p, int id, int depth, int[] next, StringBuilder s) {
        if (depth > 50 || next[0] >= AI_MAX_ELEMENTS || s.length() >= AI_MAX_CHARS) return;
        android.view.accessibility.AccessibilityNodeInfo n = p.createAccessibilityNodeInfo(id);
        if (n == null) return;
        Rect r = new Rect();
        n.getBoundsInScreen(r);
        if (id != android.view.accessibility.AccessibilityNodeProvider.HOST_VIEW_ID && n.isVisibleToUser() && !r.isEmpty()) {
            boolean password = n.isPassword();
            CharSequence text = n.getText() != null ? n.getText() : n.getContentDescription();
            aiAdd(r, aiSafe(n.getClassName()), password ? "" : aiSafe(text), n.isEnabled(), n.isClickable(), n.isLongClickable(), n.isFocusable(), n.isSelected(), password, next, s);
        }
        for (int i = 0; i < n.getChildCount() && next[0] < AI_MAX_ELEMENTS && s.length() < AI_MAX_CHARS; i++) {
            int child = android.view.accessibility.AccessibilityNodeInfo.getVirtualDescendantId(n.getChildId(i));
            if (child != android.view.accessibility.AccessibilityNodeProvider.HOST_VIEW_ID) aiNode(p, child, depth + 1, next, s);
        }
        n.recycle();
    }

    private static void aiAdd(Rect r, String role, String label, boolean enabled, boolean clickable, boolean longClickable, boolean focusable, boolean selected, boolean password, int[] next, StringBuilder s) {
        if (next[0] >= AI_MAX_ELEMENTS || s.length() >= AI_MAX_CHARS) return;
        if (s.length() > 0) s.append('\n');
        s.append(next[0]++).append('\t').append(r.left).append('\t').append(r.top).append('\t').append(r.right).append('\t').append(r.bottom)
                .append('\t').append(enabled ? 'e' : '-').append(clickable ? 'c' : '-').append(longClickable ? 'l' : '-').append(focusable ? 'f' : '-').append(selected ? 's' : '-')
                .append('\t').append(aiSafe(role)).append('\t').append(password ? "[redacted]" : aiSafe(label));
    }

    private static String aiSafe(CharSequence value) {
        if (value == null) return "";
        StringBuilder s = new StringBuilder();
        for (int i = 0; i < value.length() && s.length() < 120; i++) {
            char c = value.charAt(i);
            s.append(c < 32 || c == '\t' || c == '|' ? ' ' : c);
        }
        return s.toString().trim();
    }

    static void views(String only) {
        WindowManagerGlobal g = WindowManagerGlobal.getInstance();
        for (String n : g.getViewRootNames()) { Log.w("views", "== " + n); tree(g.getRootView(n), 0, only); }
    }
    static void app(String pkg) { if (!pkg.equals(Pm.get().app.packageName)) Adb.open(pkg); }
    /** Where somebody could tap in the window in front, and with an "e" where he could write: for the script command "jelajah". Another app is in front? Then this one opens again. */
    static void spots(String pkg) {
        if (!pkg.isEmpty() && !pkg.equals(Pm.get().app.packageName)) { Adb.open(pkg); return; }
        WindowManagerGlobal g = WindowManagerGlobal.getInstance();
        StringBuilder s = new StringBuilder("spots ").append(Pm.get().app.packageName);
        String[] n = g.getViewRootNames();
        for (int i = n.length - 1; i >= 0; i--) {
            View v = g.getRootView(n[i]);
            if (v == null || !(v.getLayoutParams() instanceof WindowManager.LayoutParams) || (((WindowManager.LayoutParams) v.getLayoutParams()).flags & (WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE | WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE)) != 0) continue;
            int[] at = new int[2];
            v.getLocationOnScreen(at);
            spot(v, at, new Rect(), s);
            break;
        }
        Sys.host(s.toString());
    }
    private static void spot(View v, int[] at, Rect r, StringBuilder s) {
        if (v.getVisibility() != View.VISIBLE || v.getAlpha() == 0 || s.length() > 3000) return;
        if (v.isEnabled() && (v.isClickable() || v.isLongClickable() || v.onCheckIsTextEditor()) && v.getGlobalVisibleRect(r)) s.append(' ').append(at[0] + r.centerX()).append(',').append(at[1] + r.centerY()).append(v.onCheckIsTextEditor() ? "e" : "");
        // a view that draws its buttons and fields itself (all of Compose is one) names them to those who cannot see it
        android.view.accessibility.AccessibilityNodeProvider p = v.getAccessibilityNodeProvider();
        if (p != null) node(p, android.view.accessibility.AccessibilityNodeProvider.HOST_VIEW_ID, 0, r, s);
        if (v instanceof ViewGroup) for (int i = 0; i < ((ViewGroup) v).getChildCount(); i++) spot(((ViewGroup) v).getChildAt(i), at, r, s);
    }
    private static void node(android.view.accessibility.AccessibilityNodeProvider p, int id, int deep, Rect r, StringBuilder s) {
        android.view.accessibility.AccessibilityNodeInfo n = deep > 60 || s.length() > 3000 ? null : p.createAccessibilityNodeInfo(id);
        if (n == null) return;
        n.getBoundsInScreen(r);
        if (id != android.view.accessibility.AccessibilityNodeProvider.HOST_VIEW_ID && n.isVisibleToUser() && n.isEnabled() && !r.isEmpty() && (n.isClickable() || n.isLongClickable() || n.isEditable())) s.append(' ').append(r.centerX()).append(',').append(r.centerY()).append(n.isEditable() ? "e" : "");
        for (int i = 0; i < n.getChildCount(); i++) { int k = android.view.accessibility.AccessibilityNodeInfo.getVirtualDescendantId(n.getChildId(i)); if (k != android.view.accessibility.AccessibilityNodeProvider.HOST_VIEW_ID) node(p, k, deep + 1, r, s); }
        n.recycle();
    }
    /** Does the activity in front show nothing but one view that draws for itself? */
    static boolean alone() {
        Atm.Act a = Atm.get().resumed;
        WindowManagerGlobal g = WindowManagerGlobal.getInstance();
        int[] n = new int[2];
        for (String s : g.getViewRootNames()) { View v = g.getRootView(s); if (a != null && v != null && v.getLayoutParams() instanceof WindowManager.LayoutParams && ((WindowManager.LayoutParams) v.getLayoutParams()).token == a.token) count(v, n); }
        return n[0] == 1 && n[1] == 0;
    }
    /** Views that draw for themselves, and others that one can see */
    private static void count(View v, int[] n) {
        if (v.getVisibility() != View.VISIBLE || v.getAlpha() == 0 || v.getWidth() == 0 || v.getHeight() == 0) return;
        if (v instanceof SurfaceView) { n[0]++; return; }
        if (v instanceof ViewGroup) for (int i = 0; i < ((ViewGroup) v).getChildCount(); i++) count(((ViewGroup) v).getChildAt(i), n);
        // what lies behind the bars of the system is a plain one
        else if (v.getClass() != View.class) n[1]++;
    }
    private static void tree(View v, int d, String only) {
        if (v == null) return;
        Rect r = new Rect();
        int[] at = new int[2];
        v.getLocationOnScreen(at);
        StringBuilder s = new StringBuilder();
        for (int i = 0; i < d; i++) s.append(' ');
        s.append(v.getClass().getName()).append(' ').append(at[0]).append(',').append(at[1]).append(' ').append(v.getWidth()).append('x').append(v.getHeight());
        if (v.getVisibility() != View.VISIBLE) s.append(v.getVisibility() == View.GONE ? " gone" : " invisible");
        if (v.getAlpha() != 1) s.append(" alpha ").append(v.getAlpha());
        if (v.getTranslationX() != 0 || v.getTranslationY() != 0) s.append(" moved ").append(v.getTranslationX()).append(',').append(v.getTranslationY());
        if (v.isClickable()) s.append(" click");
        if (v.isFocused()) s.append(" focus");
        if (v.isLayoutRequested()) s.append(" wants-layout");
        if (v.getId() > 0) try { s.append(" #").append(v.getResources().getResourceEntryName(v.getId())); } catch (Exception e) { }
        if (v.getContentDescription() != null) s.append(" (").append(v.getContentDescription()).append(')');
        if (v instanceof TextView) { TextView t = (TextView) v; s.append(" \"").append(t.getText()).append("\" size ").append(t.getTextSize()); if (t.getLetterSpacing() != 0) s.append(" spacing ").append(t.getLetterSpacing()); if (t.getFontVariationSettings() != null) s.append(' ').append(t.getFontVariationSettings()); if (t.getTypeface() != null) s.append(" weight ").append(t.getTypeface().getWeight()); }
        android.graphics.drawable.Drawable b = v.getBackground();
        if (b != null) s.append(" bg ").append(b.getClass().getSimpleName());
        if (b instanceof android.graphics.drawable.ColorDrawable) s.append(' ').append(Integer.toHexString(((android.graphics.drawable.ColorDrawable) b).getColor()));
        if (v.getAccessibilityNodeProvider() != null) s.append(" virtual");
        if (only.isEmpty() || s.indexOf(only) >= 0) Log.w("views", s.toString());
        if (v instanceof ViewGroup) for (int i = 0; i < ((ViewGroup) v).getChildCount(); i++) tree(((ViewGroup) v).getChildAt(i), d + 1, only);
    }
}
