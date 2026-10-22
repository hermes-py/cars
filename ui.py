import pygame


class HUD:
    def __init__(self, font_name="Consolas", size=15):
        self.font = pygame.font.SysFont(font_name, size)

    def draw(self, surface, generation, alive_count, pop_size, best_score, best_drift,
             turbo_mode, editor_mode=False, track_width=40, is_drawing=False, stats=None):
        stats = stats or {}
        if editor_mode:
            hud_text = [
                "=== HARİTA EDİTÖR MODU ===",
                f"Yol Yarı Genişliği : {track_width} px  (fare tekerleği)",
                f"Çizilen Parça      : {stats.get('strokes', 0)}",
                f"Durum              : {stats.get('editor_status', '')}",
                "",
                "[Sol Tık + Sürükle]  Bir yol çiz; FAREYİ BIRAKINCA o yol biter",
                "[Tekrar Tık + Çiz]   Yeni bir yol (ayrılan yol / çıkmaz sokak)",
                "[Yeşil Halkada Bırak] Ana devreyi kapatır (yolu 2-3 kez dolandırıp sonra bağlayabilirsin)",
                "[Ucu Yola Yaklaştır] Mevcut yola kavşak olarak bağlanır (sarı halka)",
                "[Shift+Tık] Turuncu uç, sonra başka turuncu uç: iki yolu BİRLEŞTİRİR (aynı yolun uçları = halka)",
                "[Yolları Kesiştir]   Sonraki yol ÜSTTEN geçer (köprü / 8 şekli)",
                "",
                "[ENTER]     Pisti Kur ve Simülasyona Dön",
                "[Sağ Tık / BACKSPACE] Son yolu geri al",
                "[C]         Hepsini temizle",
                "[E]         Editörden çık   (E ile girince mevcut pist yüklenir, Shift+E = boş tuval)",
            ]
        else:
            lap = max(1.0, stats.get("lap_len", 1.0))
            last = stats.get("last_progress", 0.0)
            best = stats.get("best_progress", 0.0)
            hud_text = [
                f"Jenerasyon    : {generation}",
                f"Hayatta Kalan : {alive_count}/{pop_size}",
                f"Zorluk Seviyesi: {'ÖZEL PİST' if stats.get('custom') else stats.get('level', 0)}"
                f"   (Oto: {'AÇIK' if stats.get('auto_level') else 'KAPALI'})",
                f"Pist Özellikleri: {stats.get('junctions', 0)} kavşak, "
                f"{stats.get('crossings', 0)} köprü, {stats.get('layers', 0) + 1} katman",
                f"Tur Uzunluğu  : {int(lap)} px",
                "",
                f"Son Nesil     : {last / lap:.2f} tur  ({stats.get('last_laps', 0)} tam tur)",
                f"Rekor (bu pist): {best / lap:.2f} tur",
                f"En Yüksek Skor: {int(best_score)}",
                f"En İyi Drift  : {int(best_drift)} Puan",
                f"Durgunluk     : {stats.get('stagnation', 0)} nesil",
                f"Tur Elemesi  : {stats.get('culls', 0)} bu nesil / {stats.get('total_culls', 0)} toplam",
                f"Sensör Sayısı : {stats.get('sensors', 7)}   (← / → ile değiştir)",
                f"Gizli Nöron   : {stats.get('hidden', 0)}",
                f"Hız Sınırı Geni: {stats.get('speed_cap', 1.0):.2f}  (1.00 = sınırsız)",
                f"FPS           : {stats.get('fps', 0):.0f}",
                f"Turbo Mod [T] : {'AÇIK (zaman bütçeli)' if turbo_mode else 'KAPALI'}",
                "",
                "[E] Harita Editörü     [R] Yeni Pist (aynı seviye)",
                "[+/-] Zorluk Seviyesi  [A] Otomatik Zorluğu Aç/Kapat",
                "[S] Kaydet  [L] Yükle  [T] Turbo  [H] Grafikleri Gizle",
                "[← / →]  Sensör sayısını azalt / arttır",
            ]
            if stats.get("note"):
                hud_text.insert(0, stats["note"])
            if stats.get("level_up"):
                hud_text.insert(0, ">>> PİST GEÇİLDİ! YENİ VE DAHA ZOR PİST <<<")

        for i, text in enumerate(hud_text):
            if editor_mode:
                color = (255, 215, 0)
            elif text.startswith(">>>"):
                color = (120, 255, 140)
            elif ("Drift" in text or "Turbo" in text or "Editör" in text
                  or "Seviye" in text or "Özellik" in text or "Sensör" in text):
                color = (0, 255, 160)
            else:
                color = (230, 230, 230)
            surface.blit(self.font.render(text, True, color), (15, 12 + i * 19))
