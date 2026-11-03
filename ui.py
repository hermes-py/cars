import pygame


class HUD:
    LINE_H = 19
    PAD = 10
    PANEL_COLOR = (10, 12, 18, 175)        # translucent dark backdrop: text stays readable over the track

    def __init__(self, font_name="Consolas", size=15):
        self.font = pygame.font.SysFont(font_name, size)
        self._text_cache = {}              # (text, colour) -> rendered surface
        self._panel = None
        self._panel_size = (0, 0)

    # ------------------------------------------------------------------
    def _render(self, text, color):
        """Do not re-render the same text every frame (the HUD has ~30 lines)."""
        key = (text, color)
        surf = self._text_cache.get(key)
        if surf is None:
            if len(self._text_cache) > 600:        # changing numbers (FPS...) must not pile up forever
                self._text_cache.clear()
            surf = self.font.render(text, True, color)
            self._text_cache[key] = surf
        return surf

    @staticmethod
    def _note_lines(note):
        """Splits a long warning note into lines at the ' | ' separator (so it fits on screen)."""
        return [part.strip() for part in note.split(" | ") if part.strip()]

    def _draw_panel(self, surface, width, height):
        size = (width + 2 * self.PAD, height + 2 * self.PAD)
        if self._panel is None or self._panel_size != size:
            self._panel = pygame.Surface(size, pygame.SRCALPHA)
            self._panel.fill(self.PANEL_COLOR)
            self._panel_size = size
        surface.blit(self._panel, (15 - self.PAD, 12 - self.PAD))

    # ------------------------------------------------------------------
    def draw(self, surface, generation, alive_count, pop_size, best_score, best_drift,
             turbo_mode, editor_mode=False, track_width=40, is_drawing=False, stats=None):
        stats = stats or {}
        if editor_mode:
            hud_text = [
                "=== MAP EDITOR MODE ===",
                f"Road Half-Width    : {track_width} px  (mouse wheel)",
                f"Strokes Drawn      : {stats.get('strokes', 0)}",
                f"Status             : {stats.get('editor_status', '')}",
                "",
                "[Left Click + Drag]  Draw a road; RELEASING the mouse ends that road",
                "[Click + Draw Again] A new road (side road / dead end)",
                "[Release on Green Ring] Closes the main circuit (you can wind the road 2-3 times before joining it)",
                "[Move an End to a Road] It attaches to the existing road as a junction (yellow ring)",
                "[Shift+Click] Orange end, then another orange end: JOINS the two roads (both ends of one road = loop)",
                "[Cross Roads]       The next road passes OVER (bridge / figure-8)",
                "",
                "[ENTER]     Build the track and return to the simulation",
                "[Right Click / BACKSPACE] Undo the last road",
                "[C]         Clear everything",
                "[E]         Leave the editor   (entering with E loads the current track, Shift+E = blank canvas)",
            ]
        else:
            lap = max(1.0, stats.get("lap_len", 1.0))
            last = stats.get("last_progress", 0.0)
            best = stats.get("best_progress", 0.0)
            hud_text = [
                f"Generation      : {generation}",
                f"Alive           : {alive_count}/{pop_size}",
                f"Difficulty Level: {'CUSTOM TRACK' if stats.get('custom') else stats.get('level', 0)}"
                f"   (Auto: {'ON' if stats.get('auto_level') else 'OFF'})",
                f"Track Features  : {stats.get('junctions', 0)} junctions, "
                f"{stats.get('crossings', 0)} bridges, {stats.get('layers', 0) + 1} layers",
                f"Lap Length      : {int(lap)} px",
                "",
                f"Last Generation : {last / lap:.2f} laps  ({stats.get('last_laps', 0)} full laps)",
                f"Record (track)  : {best / lap:.2f} laps",
                f"Best Score      : {int(best_score)}",
                f"Best Drift      : {int(best_drift)} points",
                f"Stagnation      : {stats.get('stagnation', 0)} generations",
                f"Lap Culling     : {stats.get('culls', 0)} this gen / {stats.get('total_culls', 0)} total",
                f"Sensors         : {stats.get('sensors', 7)}   (left / right arrows to change)",
                f"Hidden Neurons  : {stats.get('hidden', 0)}   (K = more, L = fewer, Shift = x4)",
                f"Speed-Limit Gene: {stats.get('speed_cap', 1.0):.2f}  (1.00 = unlimited)",
                f"FPS             : {stats.get('fps', 0):.0f}",
                f"Turbo Mode [T]  : {'ON (time-budgeted)' if turbo_mode else 'OFF'}",
                "",
                "[E] Map Editor     [R] New Track (same level)",
                "[+/-] or [Up/Down] Difficulty Level  [A] Toggle Auto Difficulty",
                "[S] Save  [O] Load  [T] Turbo  [H] Hide Graphics  [P/Space] Pause",
                "[Left / Right] Fewer / more sensors   [K / L] More / fewer hidden neurons",
            ]
            if stats.get("gfx_hidden"):
                hud_text.insert(0, "Graphics HIDDEN - the simulation keeps running ([H] to show again)")
            if stats.get("paused"):
                hud_text.insert(0, ">>> PAUSED  ([P] / [Space] to resume) <<<")
            if stats.get("note"):
                for line in reversed(self._note_lines(stats["note"])):
                    hud_text.insert(0, line)
            if stats.get("level_up"):
                hud_text.insert(0, ">>> TRACK BEATEN! NEW AND HARDER TRACK <<<")

        # backdrop panel (sized to the longest line)
        rendered = []
        for text in hud_text:
            if editor_mode:
                color = (255, 215, 0)
            elif text.startswith(">>>"):
                color = (120, 255, 140)
            elif text.startswith("Graphics HIDDEN"):
                color = (255, 200, 90)
            elif ("Drift" in text or "Turbo" in text or "Editor" in text
                  or "Level" in text or "Features" in text or "Sensors" in text
                  or "Hidden" in text):
                color = (0, 255, 160)
            else:
                color = (230, 230, 230)
            rendered.append(self._render(text, color) if text else None)

        width = max((s.get_width() for s in rendered if s is not None), default=0)
        self._draw_panel(surface, width, len(hud_text) * self.LINE_H)
        for i, surf in enumerate(rendered):
            if surf is not None:
                surface.blit(surf, (15, 12 + i * self.LINE_H))
