import numpy as np
import pygame
import atexit

# ── Constants ─────────────────────────────────────────────────────────────────
BG           = (0, 0, 0)
WEIGHT_TOPK  = 0.99
NODE_R       = 13
DY           = 38
DX           = 200
MY           = 60
BAR_W        = 55
BAR_H        = 10
BAR_GAP      = 18
BIAS_FS      = 10
OUT_FS       = 11
MAX_DISPLAY  = 20
GAP_EXTRA    = 4
IMG_PX       = 400      # displayed size of the digit image in pixels
IMG_MARGIN   = 50       # gap between image panel and network
MX           = 80       # left margin (before image panel)
# ─────────────────────────────────────────────────────────────────────────────


class NNVisualizer:
    def __init__(self, structure):
        self.structure = structure
        n_layers = len(structure)
        half = MAX_DISPLAY // 2

        self.display_idx = []
        self.compressed  = []
        for n in structure:
            if n <= MAX_DISPLAY:
                self.display_idx.append(list(range(n)))
                self.compressed.append(False)
            else:
                self.display_idx.append(list(range(half)) + list(range(n - half, n)))
                self.compressed.append(True)

        def layer_height(l):
            return (len(self.display_idx[l]) - 1) + (GAP_EXTRA if self.compressed[l] else 0)

        max_height = max(layer_height(l) for l in range(n_layers))

        # network is shifted right to make room for the image panel
        net_offset = MX + IMG_PX + IMG_MARGIN

        self.positions = []
        for l in range(n_layers):
            cx    = net_offset + l * DX
            lh    = layer_height(l)
            top_y = MY + (max_height - lh) / 2 * DY
            ys = []
            for i in range(len(self.display_idx[l])):
                if i < half or not self.compressed[l]:
                    ys.append(int(top_y + i * DY))
                else:
                    ys.append(int(top_y + (i + GAP_EXTRA) * DY))
            self.positions.append([(cx, y) for y in ys])

        win_w = net_offset + (n_layers - 1) * DX + MX + BAR_GAP + BAR_W + 90
        win_h = MY * 2 + max_height * DY
        self._size   = (win_w, win_h)
        self._win_h  = win_h
        self._img_x  = MX
        self._img_y  = MY + 20

        badge_bottom     = self._img_y + IMG_PX + 14 + 65   # panel_y + badge height
        graph_top        = badge_bottom + 28                   # room for the title above the box
        self._graph_x    = MX
        self._graph_w    = IMG_PX
        self._graph_y    = graph_top
        self._graph_h    = max(80, win_h - MY // 2 - graph_top)
        self._sep_x      = MX + IMG_PX + IMG_MARGIN // 2
        self._train_accs    = []
        self._test_accs     = []
        self._reset_pending = False
        self._drawing       = np.zeros((28, 28), dtype=np.float32)
        self._user_drawing  = False
        self._mouse_down    = False
        self._last_paint    = None

        pygame.init()
        self.screen     = pygame.display.set_mode(self._size, pygame.RESIZABLE)
        pygame.display.set_caption('Neural Network Visualizer')
        self._canvas    = pygame.Surface(self._size)
        self._line_surf = pygame.Surface(self._size, pygame.SRCALPHA)
        self._font_bias = pygame.font.SysFont('monospace', BIAS_FS)
        self._font_out  = pygame.font.SysFont('monospace', OUT_FS)
        self._font_dots  = pygame.font.SysFont('monospace', 20)
        self._font_title = pygame.font.SysFont('monospace', 18, bold=True)
        self._font_lbl  = pygame.font.SysFont('monospace', 15)
        self._font_big  = pygame.font.SysFont('monospace', 36, bold=True)
        self._open      = True
        atexit.register(self._wait_on_exit)

    # ─────────────────────────────────────────────────────────────────────────

    def _draw_graph(self, c):
        gx, gy = self._graph_x, self._graph_y
        gw, gh = self._graph_w, self._graph_h
        n = len(self._train_accs)
        if n == 0:
            return

        pygame.draw.rect(c, (14, 14, 14), (gx, gy, gw, gh))
        pygame.draw.rect(c, (62, 62, 62), (gx, gy, gw, gh), 1)

        for pct in [25, 50, 75, 100]:
            y = gy + gh - int(gh * pct / 100)
            pygame.draw.line(c, (40, 40, 40), (gx + 1, y), (gx + gw - 1, y))
            lbl = self._font_lbl.render(f'{pct}%', True, (72, 72, 72))
            c.blit(lbl, (gx + gw - lbl.get_width() - 5, y + 2))

        def to_x(j):
            return gx + int(j * (gw - 1) / max(n - 1, 1))

        def to_y(acc):
            return gy + gh - 1 - int((gh - 2) * min(acc, 100) / 100)

        pts_train = [(to_x(j), to_y(self._train_accs[j])) for j in range(n)]
        pts_test  = [(to_x(j), to_y(self._test_accs[j]))  for j in range(n)]

        if len(pts_train) > 1:
            pygame.draw.lines(c, (50, 210, 230), False, pts_train, 2)
        if len(pts_test) > 1:
            pygame.draw.lines(c, (255, 165, 50), False, pts_test, 2)

        pygame.draw.circle(c, (50,  210, 230), pts_train[-1], 4)
        pygame.draw.circle(c, (255, 165, 50),  pts_test[-1],  4)

        # ── X-axis epoch ticks ────────────────────────────────────────────
        if n < 10:
            step = 1
        else:
            mag  = 10 ** (len(str(n // 5)) - 1)
            step = max(1, (n // 5 // mag) * mag)
        tick_epochs = list(range(0, n, step))
        if (n - 1) not in tick_epochs:
            tick_epochs.append(n - 1)
        for ep in tick_epochs:
            tx = to_x(ep)
            pygame.draw.line(c, (65, 65, 65), (tx, gy + 1),  (tx, gy + gh - 1))
            pygame.draw.line(c, (140, 140, 140), (tx, gy + gh), (tx, gy + gh + 4))
            lbl = self._font_bias.render(str(ep), True, (160, 160, 160))
            c.blit(lbl, (tx - lbl.get_width() // 2, gy + gh + 5))

        title = self._font_title.render('Accuracy', True, (130, 130, 130))
        c.blit(title, (gx + gw // 2 - title.get_width() // 2, gy - title.get_height() - 3))

        ep_lbl = self._font_lbl.render(f'epoch  {n:,}', True, (160, 160, 160))
        c.blit(ep_lbl, (gx + 7, gy + 7))

        tr_lbl = self._font_lbl.render(f'train  {self._train_accs[-1]:.1f}%', True, (50, 210, 230))
        te_lbl = self._font_lbl.render(f'test   {self._test_accs[-1]:.1f}%',  True, (255, 165, 50))
        row_h  = tr_lbl.get_height()
        pad    = 6
        leg_w  = max(tr_lbl.get_width(), te_lbl.get_width()) + 22 + pad * 2
        leg_h  = row_h * 2 + 7 + pad * 2
        leg_x  = gx + gw - leg_w - 5
        leg_y  = gy + gh - leg_h - 5
        pygame.draw.rect(c, (22, 22, 22), (leg_x, leg_y, leg_w, leg_h), border_radius=4)
        pygame.draw.rect(c, (52, 52, 52), (leg_x, leg_y, leg_w, leg_h), 1, border_radius=4)
        rx  = leg_x + leg_w - pad
        ty1 = leg_y + pad
        ty2 = leg_y + pad + row_h + 7
        c.blit(tr_lbl, (rx - tr_lbl.get_width(), ty1))
        c.blit(te_lbl, (rx - te_lbl.get_width(), ty2))
        sw_x = leg_x + pad
        pygame.draw.line(c, (50, 210, 230), (sw_x, ty1 + row_h // 2), (sw_x + 14, ty1 + row_h // 2), 2)
        pygame.draw.line(c, (255, 165, 50), (sw_x, ty2 + row_h // 2), (sw_x + 14, ty2 + row_h // 2), 2)

    def update(self, A, W, b, image=None, label=None, train_acc=None, test_acc=None):
        c = self._canvas
        c.fill(BG)
        self._line_surf.fill((0, 0, 0, 0))

        n_layers     = len(self.structure)
        global_max_a = max(float(np.max(np.abs(np.array(A[l]).flatten())))
                           for l in range(1, n_layers)) + 1e-8
        input_max_a  = float(np.max(np.abs(np.array(A[0]).flatten()))) + 1e-8
        A_out      = np.array(A[-1]).flatten()
        pred       = int(np.argmax(A_out))
        confidence = float(A_out[pred]) * 100
        correct    = (label is not None) and (label == pred)

        if confidence < 50:
            accent     = (255, 160, 40)
            border_col = (200, 120, 30)
            outer_col  = (140, 90, 20) if label is not None else (50, 50, 50)
        elif correct:
            accent     = (100, 220, 100)
            border_col = (80,  200, 80)
            outer_col  = (55,  150, 55)
        else:
            accent     = (220, 100, 100)
            border_col = (200, 80,  80)
            outer_col  = (150, 55,  55) if label is not None else (50, 50, 50)

        # ── Vertical separator ────────────────────────────────────────────
        pygame.draw.line(c, (30, 30, 30),
                         (self._sep_x, MY // 2), (self._sep_x, self._size[1] - MY // 2))

        # ── Digit image ───────────────────────────────────────────────────
        if image is not None:
            img = np.array(image).flatten()
            img = (img * 255).astype(np.uint8).reshape(28, 28)
            rgb = np.stack([img, img, img], axis=0).transpose(2, 1, 0)
            surf = pygame.surfarray.make_surface(rgb)
            surf = pygame.transform.scale(surf, (IMG_PX, IMG_PX))
            pygame.draw.rect(c, outer_col,
                             (self._img_x - 3, self._img_y - 3, IMG_PX + 6, IMG_PX + 6), 2,
                             border_radius=2)
            c.blit(surf, (self._img_x, self._img_y))
            pygame.draw.rect(c, (55, 55, 55),
                             (self._img_x - 1, self._img_y - 1, IMG_PX + 2, IMG_PX + 2), 1)

        # ── Label / prediction badges ─────────────────────────────────────
        bw, bh  = 110, 65
        gap     = 14
        panel_y = self._img_y + IMG_PX + 14

        if label is not None:
            bx = self._img_x + (IMG_PX - bw * 2 - gap) // 2
            pygame.draw.rect(c, (22, 22, 22), (bx, panel_y, bw, bh), border_radius=6)
            pygame.draw.rect(c, (58, 58, 58), (bx, panel_y, bw, bh), 1, border_radius=6)
            hdr = self._font_out.render('TRUE', True, (82, 82, 82))
            c.blit(hdr, (bx + bw // 2 - hdr.get_width() // 2, panel_y + 7))
            num = self._font_big.render(str(int(label)), True, (180, 180, 180))
            c.blit(num, (bx + bw // 2 - num.get_width() // 2,
                         panel_y + bh - num.get_height() - 7))
            bx += bw + gap
        else:
            bx = self._img_x + (IMG_PX - bw) // 2

        pygame.draw.rect(c, (22, 22, 22), (bx, panel_y, bw, bh), border_radius=6)
        pygame.draw.rect(c, border_col,   (bx, panel_y, bw, bh), 1, border_radius=6)
        hdr = self._font_out.render('PRED', True, (82, 82, 82))
        c.blit(hdr, (bx + bw // 2 - hdr.get_width() // 2, panel_y + 7))
        num = self._font_big.render(str(pred), True, accent)
        c.blit(num, (bx + bw // 2 - num.get_width() // 2,
                     panel_y + bh - num.get_height() - 7))

        conf = self._font_big.render(f'{confidence:.0f}%', True, accent)
        c.blit(conf, (bx + bw + 12,
                      panel_y + bh // 2 - conf.get_height() // 2))

        if train_acc is not None:
            self._train_accs.append(train_acc)
        if test_acc is not None:
            self._test_accs.append(test_acc)
        self._draw_graph(c)

        # ── Weight lines ──────────────────────────────────────────────────
        for l in range(n_layers - 1):
            Wl     = np.array(W[l])
            max_w  = float(np.max(np.abs(Wl))) + 1e-8
            W_sub  = Wl[np.ix_(self.display_idx[l + 1], self.display_idx[l])]
            thresh = float(np.quantile(np.abs(W_sub), 1.0 - WEIGHT_TOPK))

            for i, p1 in enumerate(self.positions[l]):
                for j, p2 in enumerate(self.positions[l + 1]):
                    w = float(W_sub[j, i])
                    if abs(w) < thresh:
                        continue
                    norm  = float(np.clip(abs(w) / max_w, 0, 1))
                    alpha = int(25 + 230 * norm)
                    width = max(1, int(0.5 + 2.5 * norm))
                    color = (255, int(55*(1-norm)), int(25*(1-norm)), alpha) if w >= 0 \
                            else (int(40*(1-norm)), int(130*norm+80), int(190*norm+60), alpha)
                    pygame.draw.line(self._line_surf, color, p1, p2, width)

        c.blit(self._line_surf, (0, 0))

        # ── Nodes ─────────────────────────────────────────────────────────
        for l in range(n_layers):
            A_arr = np.array(A[l]).flatten()
            b_arr = np.array(b[l - 1]).flatten() if l > 0 else None
            max_b = (float(np.max(np.abs(b_arr))) + 1e-8) if b_arr is not None else 1.0
            scale = input_max_a if l == 0 else global_max_a

            if b_arr is None:
                base_ring = (210, 210, 210)
            else:
                bvs      = [float(b_arr[i]) for i in self.display_idx[l]]
                b_n      = float(np.clip(np.mean(np.abs(bvs)) / max_b, 0, 1))
                sat      = int(140 + 115 * b_n)
                base_ring = (sat, int(sat*0.18), int(sat*0.10)) if np.mean(bvs) >= 0 \
                            else (int(sat*0.15), int(sat*0.50), int(sat*0.75))

            for i, (cx, cy) in enumerate(self.positions[l]):
                real_i   = self.display_idx[l][i]
                a_norm   = float(np.clip(abs(A_arr[real_i]) / scale, 0, 1))
                bright   = int(a_norm * 255)
                fill_col = (bright, bright, bright)

                if b_arr is not None:
                    bv  = float(b_arr[real_i])
                    b_n = float(np.clip(abs(bv) / max_b, 0, 1))
                    sat = int(140 + 115 * b_n)
                    ring_col = (sat, int(sat*0.18), int(sat*0.10)) if bv >= 0 \
                               else (int(sat*0.15), int(sat*0.50), int(sat*0.75))
                else:
                    ring_col = (210, 210, 210)

                pygame.draw.circle(c, ring_col, (cx, cy), NODE_R)
                pygame.draw.circle(c, fill_col,  (cx, cy), NODE_R - 2)

                if b_arr is not None:
                    bv    = float(b_arr[real_i])
                    b_n   = float(np.clip(abs(bv) / max_b, 0, 1))
                    t_sat = int(120 + 100 * b_n)
                    t_col = (t_sat, int(t_sat*0.18), int(t_sat*0.10)) if bv >= 0 \
                            else (int(t_sat*0.15), int(t_sat*0.50), int(t_sat*0.75))
                    surf  = self._font_bias.render(f'{bv:+.1f}', True, t_col)
                    x_off = NODE_R + 3 if l < n_layers - 1 else -(surf.get_width() + NODE_R + 3)
                    c.blit(surf, (cx + x_off, cy - surf.get_height() // 2))

            if self.compressed[l]:
                half   = MAX_DISPLAY // 2
                top_cy = self.positions[l][half - 1][1]
                bot_cy = self.positions[l][half][1]
                mid_y  = (top_cy + bot_cy) // 2
                cx     = self.positions[l][0][0]
                n_real = self.structure[l]

                dot_r = 2; dot_step = 12; y = top_cy + dot_step
                while y < bot_cy - dot_step:
                    pygame.draw.circle(c, base_ring, (cx, int(y)), dot_r)
                    y += dot_step

                badge_surf = self._font_dots.render(str(n_real), True, (200, 200, 200))
                bw = badge_surf.get_width() + 14
                bh = badge_surf.get_height() + 6
                badge_rect = pygame.Rect(cx - bw//2, mid_y - bh//2, bw, bh)
                pygame.draw.rect(c, (40, 40, 40), badge_rect, border_radius=4)
                pygame.draw.rect(c, (90, 90, 90), badge_rect, 1, border_radius=4)
                c.blit(badge_surf, (cx - badge_surf.get_width()//2,
                                              mid_y - badge_surf.get_height()//2))

        # ── Output probability bars ────────────────────────────────────────
        probs  = np.array(A[-1]).flatten()
        d_idx  = self.display_idx[-1]
        bar_x0 = self.positions[-1][0][0] + NODE_R + BAR_GAP

        for i, ((_, cy), p) in enumerate(zip(self.positions[-1], probs[d_idx])):
            real_k = d_idx[i]
            pygame.draw.rect(c, (255, 255, 255),
                             (bar_x0, cy - BAR_H//2, BAR_W, BAR_H), 1, border_radius=2)
            if p > 0.005:
                fill_w = max(1, int((BAR_W - 2) * float(p)))
                pygame.draw.rect(c, (255, 255, 255),
                                 (bar_x0+1, cy - BAR_H//2+1, fill_w, BAR_H-2), border_radius=1)
            lbl = self._font_out.render(f'{real_k}   {p:.2f}', True, (220, 220, 220))
            c.blit(lbl, (bar_x0 + BAR_W + 8, cy - lbl.get_height()//2))

        pygame.transform.smoothscale(c, self.screen.get_size(), self.screen)
        pygame.display.flip()
        return True

    def _screen_to_img(self, screen_pos):
        sw, sh = self.screen.get_size()
        cw, ch = self._size
        cx = screen_pos[0] * cw / sw
        cy = screen_pos[1] * ch / sh
        if not (self._img_x <= cx < self._img_x + IMG_PX and
                self._img_y <= cy < self._img_y + IMG_PX):
            return None
        return (cx - self._img_x) * 28 / IMG_PX, (cy - self._img_y) * 28 / IMG_PX

    def _stamp(self, px, py):
        r = 1.4
        for iy in range(max(0, int(py - r - 1)), min(28, int(py + r + 2))):
            for ix in range(max(0, int(px - r - 1)), min(28, int(px + r + 2))):
                d = ((ix + 0.5 - px) ** 2 + (iy + 0.5 - py) ** 2) ** 0.5
                if d < r:
                    self._drawing[iy, ix] = min(1.0, self._drawing[iy, ix] + (1.0 - d / r) * 0.9)

    def _paint_at(self, screen_pos):
        p = self._screen_to_img(screen_pos)
        if p is None:
            self._last_paint = None
            return
        px, py = p
        if self._last_paint is not None:
            lx, ly = self._last_paint
            dist = ((px - lx) ** 2 + (py - ly) ** 2) ** 0.5
            steps = max(1, int(dist / 0.5))
            for k in range(steps + 1):
                t = k / steps
                self._stamp(lx + t * (px - lx), ly + t * (py - ly))
        else:
            self._stamp(px, py)
        self._last_paint = (px, py)
        self._user_drawing = True

    def _clear_drawing(self):
        self._drawing.fill(0)
        self._user_drawing = False

    def get_drawing(self):
        """Returns flattened (784,) float32 array if user has drawn, else None."""
        return self._drawing.flatten() if self._user_drawing else None

    def poll_arrow(self):
        """Non-blocking: returns +1, -1, or 0. Training continues regardless."""
        delta = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._open = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    self._mouse_down = True
                    self._paint_at(event.pos)
                elif event.button == 3:
                    self._clear_drawing()
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self._mouse_down = False
                    self._last_paint = None
            elif event.type == pygame.MOUSEMOTION:
                if self._mouse_down:
                    self._paint_at(event.pos)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RIGHT:
                    delta = 1
                elif event.key == pygame.K_LEFT:
                    delta = -1
                elif event.key == pygame.K_r:
                    self._reset_pending = True
                    self._train_accs.clear()
                    self._test_accs.clear()
                    self._clear_drawing()
                elif event.key == pygame.K_c:
                    self._clear_drawing()
        return delta

    def pop_reset(self):
        """Returns True once if R was pressed, then clears the flag."""
        if self._reset_pending:
            self._reset_pending = False
            return True
        return False

    def wait_for_arrow(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._open = False
                    return 0
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RIGHT:
                        return 1
                    if event.key == pygame.K_LEFT:
                        return -1
            pygame.time.wait(10)

    def _wait_on_exit(self):
        if self._open:
            self.wait()

    def wait(self):
        while self._open:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._open = False
            pygame.time.wait(30)

    def is_open(self):
        return self._open

    def close(self):
        self._open = False
        pygame.quit()
