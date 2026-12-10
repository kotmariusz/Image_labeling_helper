"""PyQt5 user interface: Annotate, Classes, Map and Warnings tabs."""
from __future__ import annotations

import os
import traceback
from typing import Dict, List, Optional

from PyQt5.QtCore import Qt, QObject, QThread, QTimer, QRectF, QPointF, QSettings, QSize, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QIcon, QImage, QPen, QPixmap, QPainter, QKeySequence, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGraphicsEllipseItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene,
    QGraphicsView, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
    QMessageBox, QProgressBar, QPushButton, QShortcut, QSpinBox, QSplitter, QTabWidget, QToolBar,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget, QGroupBox, QPlainTextEdit, QLineEdit,
    QTableWidget, QTableWidgetItem,
)

from . import store
from .store import Project, BACKGROUND, LOW_CONF, BOX, WHOLE, BG, TODO, SKIP, EXCLUDED, crop_item, load_image
from .features import compute_features, item_key
from .analysis import analyze, recluster, Result
from .export import export, PALETTE, options as export_options, FIELDS as EXPORT_FIELDS, JSON_STRUCTURES, make_json, _fill as fill_name

STATUS_TEXT = {TODO: "not labeled", BOX: "box", WHOLE: "whole image", BG: "Background",
               SKIP: "skipped", EXCLUDED: "excluded"}


def missing_packages() -> List[str]:
    out = []
    for mod, pkg in [("sklearn", "scikit-learn"), ("torch", "torch")]:
        try:
            __import__(mod)
        except Exception:
            out.append(pkg)
    return out


def install_hint(pkgs: List[str]) -> str:
    import sys
    lines = []
    rest = [p for p in pkgs if p != "torch"]
    if rest:
        lines.append("%pip install " + " ".join(rest))
    if "torch" in pkgs:
        lines.append("%pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
    return ("To install, type this in Spyder's IPython console, then restart the kernel "
            "(Consoles > Restart kernel):\n\n" + "\n".join(lines) +
            f"\n\nThis installs into the Python Spyder uses:\n{sys.executable}")


def pil_to_pixmap(im) -> QPixmap:
    im = im.convert("RGB")
    data = im.tobytes("raw", "RGB")
    qim = QImage(data, im.width, im.height, 3 * im.width, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qim)


def class_color(name: Optional[str], names: List[str]) -> QColor:
    if name == BACKGROUND:
        return QColor("#555555")
    if name == LOW_CONF:
        return QColor("#cccccc")
    if name is None or name not in names:
        return QColor("#aaaaaa")
    return QColor(PALETTE[names.index(name) % len(PALETTE)])


# ======================================================================= canvas
class ImageCanvas(QGraphicsView):
    """Shows one image; drag with the left mouse button to draw the box.
    Ctrl+wheel zooms, right-button drag pans, double-click fits to window."""
    roiChanged = pyqtSignal()
    PASS_KEYS = {Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter,
                 Qt.Key_Delete, Qt.Key_Backspace}

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#2b2b2b"))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setFocusPolicy(Qt.StrongFocus)
        self.pix_item: Optional[QGraphicsPixmapItem] = None
        self.rect_item: Optional[QGraphicsRectItem] = None
        self._start: Optional[QPointF] = None
        self._pan = None
        self.img_size = (0, 0)

    def set_image(self, pix: QPixmap, roi=None, whole=False):
        sc = self.scene()
        sc.clear()
        self.rect_item = None
        self.pix_item = sc.addPixmap(pix)
        self.img_size = (pix.width(), pix.height())
        sc.setSceneRect(QRectF(pix.rect()))
        if roi:
            self._make_rect(QRectF(*roi))
        elif whole:
            self._make_rect(QRectF(0, 0, pix.width(), pix.height()))
        self.fit()

    def fit(self):
        if self.pix_item:
            self.fitInView(self.pix_item, Qt.KeepAspectRatio)

    def _make_rect(self, r: QRectF):
        if self.rect_item is None:
            self.rect_item = self.scene().addRect(r)
            pen = QPen(QColor("#38e06c"), 2)
            pen.setCosmetic(True)
            self.rect_item.setPen(pen)
            self.rect_item.setBrush(QBrush(QColor(56, 224, 108, 40)))
        else:
            self.rect_item.setRect(r)

    def roi(self):
        if self.rect_item is None:
            return None
        r = self.rect_item.rect().normalized()
        w, h = self.img_size
        x0, y0 = max(0, int(round(r.left()))), max(0, int(round(r.top())))
        x1, y1 = min(w, int(round(r.right()))), min(h, int(round(r.bottom())))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        return [x0, y0, x1 - x0, y1 - y0]

    def clear_roi(self):
        if self.rect_item is not None:
            self.scene().removeItem(self.rect_item)
            self.rect_item = None
            self.roiChanged.emit()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.pix_item:
            self._start = self.mapToScene(e.pos())
            self._make_rect(QRectF(self._start, self._start))
        elif e.button() in (Qt.RightButton, Qt.MiddleButton):
            self._pan = e.pos()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._start is not None:
            self._make_rect(QRectF(self._start, self.mapToScene(e.pos())).normalized())
        elif self._pan is not None:
            d = e.pos() - self._pan
            self._pan = e.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._start is not None:
            self._start = None
            if self.roi() is None:
                self.clear_roi()
            self.roiChanged.emit()
        self._pan = None
        self.setCursor(Qt.CrossCursor)
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def wheelEvent(self, e):
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def keyPressEvent(self, e):
        if e.key() in self.PASS_KEYS:
            e.ignore()      # let the annotate panel handle navigation keys
        else:
            super().keyPressEvent(e)

    def enterEvent(self, e):
        self.setCursor(Qt.CrossCursor)
        super().enterEvent(e)


# ==================================================================== annotate
class AnnotatePanel(QWidget):
    changed = pyqtSignal(int)      # item index that was labeled

    HELP = ("<b>Draw</b> a box with the left mouse button, then:<br>"
            "<b>Enter / Space</b> accept box &nbsp; <b>W</b> whole image (already cropped)<br>"
            "<b>B</b> Background (nothing of interest) &nbsp; <b>S</b> skip &nbsp; <b>X</b> exclude<br>"
            "<b>Del</b> clear box &nbsp; <b>&larr; &rarr;</b> previous / next &nbsp; <b>Ctrl+Z</b> undo<br>"
            "Wheel zooms, right-drag pans, double-click fits.")

    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.canvas = ImageCanvas()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.label_box = QComboBox()
        self.label_box.setEditable(True)
        self.label_box.setInsertPolicy(QComboBox.NoInsert)
        self.label_box.lineEdit().setPlaceholderText("optional class name")
        self.label_box.lineEdit().returnPressed.connect(self.accept_box)
        self.keep_label = QCheckBox("Keep class name for next images")
        self.only_todo = QCheckBox("Then jump to next unlabeled image")
        self.only_todo.setChecked(True)
        self.counts = QLabel()
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m labeled")

        btns = []
        for text, fn in [("Accept box  [Enter]", self.accept_box), ("Whole image  [W]", self.whole),
                         ("Background  [B]", self.background), ("Skip  [S]", self.skip),
                         ("Exclude  [X]", self.exclude), ("Clear box  [Del]", self.canvas.clear_roi),
                         ("◀ Previous", lambda: self.go(-1)), ("Next ▶", lambda: self.go(1)),
                         ("Next unlabeled", self.next_todo)]:
            b = QPushButton(text)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(fn)
            btns.append(b)
        btns[2].setStyleSheet("font-weight:bold")

        side = QVBoxLayout()
        side.addWidget(self.info)
        side.addWidget(QLabel("Class (optional; empty = app proposes):"))
        side.addWidget(self.label_box)
        side.addWidget(self.keep_label)
        for b in btns[:6]:
            side.addWidget(b)
        nav = QHBoxLayout()
        nav.addWidget(btns[6])
        nav.addWidget(btns[7])
        side.addLayout(nav)
        side.addWidget(btns[8])
        side.addWidget(self.only_todo)
        side.addSpacing(8)
        side.addWidget(self.progress)
        side.addWidget(self.counts)
        side.addStretch(1)
        h = QLabel(self.HELP)
        h.setWordWrap(True)
        h.setStyleSheet("color:#666")
        side.addWidget(h)
        sw = QWidget()
        sw.setLayout(side)
        sw.setFixedWidth(340)
        lay = QHBoxLayout(self)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(sw)
        self.idx = 0

    # -------------------------------------------------------------- display
    @property
    def project(self) -> Project:
        return self.win.project

    def show_item(self, idx: int):
        p = self.project
        if not p or not p.items:
            return
        self.idx = max(0, min(idx, len(p.items) - 1))
        p.current = self.idx
        it = p.items[self.idx]
        try:
            pix = pil_to_pixmap(load_image(p.abspath(it)))
        except Exception as e:
            pix = QPixmap(200, 200)
            pix.fill(QColor("#550000"))
            self.win.log(f"Cannot open {it.file}: {e}")
        if it.size is None:
            it.size = [pix.width(), pix.height()]
        self.canvas.set_image(pix, it.roi if it.status == BOX else None, whole=it.status == WHOLE)
        self.refresh_info()
        self.canvas.setFocus()

    def refresh_info(self):
        p = self.project
        it = p.items[self.idx]
        status = STATUS_TEXT.get(it.status, it.status)
        prop = f"<br>Proposed class: <b>{it.proposed}</b>" if it.proposed and it.status != BG else ""
        lab = it.label or "—"
        self.info.setText(f"<b>{self.idx + 1} / {len(p.items)}</b><br>{it.file}<br>"
                          f"{it.size[0]}×{it.size[1]} px<br>Status: <b>{status}</b><br>Class: <b>{lab}</b>{prop}")
        names = [n for n in p.classes() if n != BACKGROUND]
        cur = self.label_box.currentText()
        self.label_box.blockSignals(True)
        self.label_box.clear()
        self.label_box.addItems(names)
        self.label_box.setEditText(cur if self.keep_label.isChecked() else (it.label if it.manual_label and it.label != BACKGROUND else ""))
        self.label_box.blockSignals(False)
        c = p.counts()
        done = c[BOX] + c[WHOLE] + c[BG]
        self.progress.setMaximum(max(1, len(p.items) - c[EXCLUDED]))
        self.progress.setValue(done)
        self.counts.setText(f"Boxes {c[BOX]} · Whole {c[WHOLE]} · Background {c[BG]}<br>"
                            f"Skipped {c[SKIP]} · Excluded {c[EXCLUDED]} · To do {c[TODO]}")

    # -------------------------------------------------------------- actions
    def _after(self):
        self.changed.emit(self.idx)
        if self.only_todo.isChecked():
            self.next_todo()
        else:
            self.go(1)

    def _label_text(self):
        return self.label_box.currentText().strip() or None

    def accept_box(self):
        roi = self.canvas.roi()
        it = self.project.items[self.idx]
        if roi is None:
            if it.status in (BOX, WHOLE, BG):
                self._after()          # already labeled: Enter just moves on
                return
            self.win.statusBar().showMessage("Draw a box first, or press W if the whole image is the object.", 4000)
            return
        w, h = it.size or self.canvas.img_size
        if roi == [0, 0, w, h]:
            self.project.set_whole(self.idx, self._label_text())
        else:
            self.project.set_box(self.idx, roi, self._label_text())
        self._after()

    def whole(self):
        self.project.set_whole(self.idx, self._label_text())
        self._after()

    def background(self):
        self.project.set_background(self.idx)
        self._after()

    def skip(self):
        self.project.set_status(self.idx, SKIP)
        self._after()

    def exclude(self):
        self.project.set_status(self.idx, EXCLUDED)
        self._after()

    def go(self, d: int):
        self.show_item(self.idx + d)

    def next_todo(self):
        items = self.project.items
        n = len(items)
        for k in range(1, n + 1):
            j = (self.idx + k) % n
            if items[j].status == TODO:
                return self.show_item(j)
        for k in range(1, n + 1):
            j = (self.idx + k) % n
            if items[j].status == SKIP:
                self.win.statusBar().showMessage("All images done; showing skipped ones.", 5000)
                return self.show_item(j)
        self.win.statusBar().showMessage("Every image is labeled or excluded. Run Analyze.", 8000)
        self.show_item(self.idx)

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.accept_box()
        elif k == Qt.Key_W:
            self.whole()
        elif k == Qt.Key_B:
            self.background()
        elif k == Qt.Key_S:
            self.skip()
        elif k == Qt.Key_X:
            self.exclude()
        elif k in (Qt.Key_Delete, Qt.Key_Backspace):
            self.canvas.clear_roi()
        elif k in (Qt.Key_Right, Qt.Key_Down, Qt.Key_PageDown):
            self.go(1)
        elif k in (Qt.Key_Left, Qt.Key_Up, Qt.Key_PageUp):
            self.go(-1)
        elif k == Qt.Key_Escape:
            self.canvas.setFocus()
        else:
            super().keyPressEvent(e)


# =================================================================== thumbnails
class ThumbGrid(QListWidget):
    """Grid of sample thumbnails. Thumbnails load in small batches so the window stays responsive."""
    SIZE = 96

    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.setViewMode(QListWidget.IconMode)
        self.setIconSize(QSize(self.SIZE, self.SIZE))
        self.setGridSize(QSize(self.SIZE + 16, self.SIZE + 30))
        self.setResizeMode(QListWidget.Adjust)
        self.setMovement(QListWidget.Static)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setUniformItemSizes(True)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemDoubleClicked.connect(lambda li: self.win.open_in_annotator(li.data(Qt.UserRole)))
        self._queue: List[QListWidgetItem] = []
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._load_some)
        self._blank = QPixmap(self.SIZE, self.SIZE)
        self._blank.fill(QColor("#dddddd"))

    def show_items(self, idxs: List[int], limit: int = 3000):
        self.clear()
        self._queue = []
        p = self.win.project
        for i in idxs[:limit]:
            it = p.items[i]
            li = QListWidgetItem(QIcon(self._blank), os.path.basename(it.file)[:16])
            li.setData(Qt.UserRole, i)
            li.setToolTip(f"{it.file}\nclass: {it.label}\nproposed: {it.proposed}\nstatus: {STATUS_TEXT.get(it.status)}")
            self.addItem(li)
            self._queue.append(li)
        self._timer.start(0)

    def _load_some(self):
        p = self.win.project
        for _ in range(12):
            if not self._queue:
                self._timer.stop()
                return
            li = self._queue.pop(0)
            try:
                i = li.data(Qt.UserRole)
            except RuntimeError:     # item was deleted by a refresh
                continue
            li.setIcon(QIcon(self.win.thumb(i)))

    def selected_idxs(self) -> List[int]:
        return [li.data(Qt.UserRole) for li in self.selectedItems()]

    def _menu(self, pos):
        idxs = self.selected_idxs()
        if not idxs:
            return
        m = QMenu(self)
        m.addAction("Open in annotator", lambda: self.win.open_in_annotator(idxs[0]))
        mv = m.addMenu(f"Move {len(idxs)} to class")
        for name in self.win.project.classes():
            mv.addAction(name, lambda n=name: self.win.move_items(idxs, n))
        mv.addSeparator()
        mv.addAction("New class…", lambda: self.win.move_items_new(idxs))
        m.addAction(f"Remove class from {len(idxs)} (unassigned)", lambda: self.win.move_items(idxs, None))
        m.addAction(f"Exclude {len(idxs)} from dataset", lambda: self.win.exclude_items(idxs))
        m.exec_(self.mapToGlobal(pos))


# ===================================================================== classes
class ClassesPanel(QWidget):
    UNASSIGNED = "(unassigned)"

    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._show_selected)
        self.grid = ThumbGrid(win)

        self.method = QComboBox()
        self.method.addItems(["auto (HDBSCAN)", "k-means"])
        self.k = QSpinBox()
        self.k.setRange(2, 100)
        self.k.setPrefix("k = ")
        self.sil = QLabel("Run Analyze to get proposed classes.")
        self.sil.setWordWrap(True)
        b_re = QPushButton("Re-cluster")
        b_re.clicked.connect(self.recluster)
        b_apply = QPushButton("Apply proposed classes")
        b_apply.setToolTip("Copy the proposed class to every sample whose class you did not set yourself.")
        b_apply.clicked.connect(lambda: self.win.apply_proposal(self.overwrite.isChecked()))
        self.overwrite = QCheckBox("also replace classes I set myself")

        g1 = QGroupBox("Proposed split")
        l1 = QVBoxLayout(g1)
        r = QHBoxLayout()
        r.addWidget(self.method)
        r.addWidget(self.k)
        r.addWidget(b_re)
        l1.addLayout(r)
        l1.addWidget(self.sil)
        l1.addWidget(b_apply)
        l1.addWidget(self.overwrite)
        self.low = QCheckBox(f"Put uncertain images in '{LOW_CONF}'")
        self.low.setToolTip("Images far from every group, or right between two groups, get their own class\n"
                            "so you can check them or keep them out of training.")
        self.low_z = QDoubleSpinBox()
        self.low_z.setRange(1.0, 10.0)
        self.low_z.setSingleStep(0.5)
        self.low_z.setPrefix("strictness ")
        self.low_z.setToolTip("Lower = more images count as low confidence. 2.5 is a good start.")
        self.low_amb = QCheckBox("also images between two groups")
        r2 = QHBoxLayout()
        r2.addWidget(self.low)
        r2.addWidget(self.low_z)
        l1.addLayout(r2)
        l1.addWidget(self.low_amb)
        l1.addWidget(QLabel("<small>Changes apply on Re-cluster.</small>"))

        g2 = QGroupBox("Edit classes")
        l2 = QVBoxLayout(g2)
        for text, fn in [("Rename…", self.rename), ("Merge selected classes…", self.merge),
                         ("Split selected class into k groups", self.split),
                         ("Move selected images to…", self.move_sel)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            l2.addWidget(b)

        left = QVBoxLayout()
        left.addWidget(g1)
        left.addWidget(QLabel("Classes (select to view, Ctrl+click for several):"))
        left.addWidget(self.list, 1)
        left.addWidget(g2)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMinimumWidth(300)
        sp = QSplitter()
        sp.addWidget(lw)
        sp.addWidget(self.grid)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)

    def refresh(self, keep_selection=True):
        p = self.win.project
        sel = {li.data(Qt.UserRole) for li in self.list.selectedItems()} if keep_selection else set()
        self.list.blockSignals(True)
        self.list.clear()
        names = list(p.classes())
        for name, n in p.classes().items():
            li = QListWidgetItem(f"{name}   ({n})")
            li.setData(Qt.UserRole, name)
            li.setForeground(class_color(name, names))
            if name == BACKGROUND:
                f = QFont()
                f.setBold(True)
                li.setFont(f)
                li.setToolTip("Protected class: cannot be renamed or merged.")
            if name == LOW_CONF:
                f = QFont()
                f.setItalic(True)
                li.setFont(f)
                li.setForeground(QColor("#c0392b"))
                li.setToolTip("Images the analysis is unsure about. Check them, then move, exclude, or leave this "
                              "class out in the Export window.")
            self.list.addItem(li)
            li.setSelected(name in sel)
        un = p.unassigned()
        if un:
            li = QListWidgetItem(f"{self.UNASSIGNED}   ({len(un)})")
            li.setData(Qt.UserRole, self.UNASSIGNED)
            self.list.addItem(li)
            li.setSelected(self.UNASSIGNED in sel)
        self.list.blockSignals(False)
        st = p.settings
        self.method.setCurrentIndex(0 if st.cluster_method == "auto" else 1)
        self.k.setValue(st.n_clusters)
        self.low.setChecked(st.low_conf)
        self.low_z.setValue(st.low_conf_z)
        self.low_amb.setChecked(st.low_conf_ambiguous)
        res = self.win.result
        if res is not None:
            txt = f"Last analysis: {res.n_proposed} proposed object classes ({res.backend} features)."
            if res.silhouette:
                best = sorted(res.silhouette.items(), key=lambda kv: -kv[1])[:3]
                txt += " Best k by silhouette: " + ", ".join(f"{k} ({s:.2f})" for k, s in best) + "."
            self.sil.setText(txt)
        self._show_selected()

    def selected_names(self) -> List[str]:
        return [li.data(Qt.UserRole) for li in self.list.selectedItems()]

    def _show_selected(self):
        p = self.win.project
        names = set(self.selected_names())
        if not names:
            self.grid.clear()
            return
        idxs = [i for i, it in enumerate(p.items)
                if (it.in_dataset and it.label in names)
                or (self.UNASSIGNED in names and it.status in (BOX, WHOLE) and it.label is None)]
        idxs.sort(key=lambda i: (p.items[i].proposed or "", p.items[i].file))
        self.grid.show_items(idxs)

    def recluster(self):
        if self.win.result is None:
            return QMessageBox.information(self, "Re-cluster", "Run Analyze first.")
        st = self.win.project.settings
        st.cluster_method = "auto" if self.method.currentIndex() == 0 else "kmeans"
        st.n_clusters = self.k.value()
        st.low_conf = self.low.isChecked()
        st.low_conf_z = self.low_z.value()
        st.low_conf_ambiguous = self.low_amb.isChecked()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            n = recluster(self.win.project, self.win.result, st.cluster_method, st.n_clusters)
            self.win.result.n_proposed = n
        finally:
            QApplication.restoreOverrideCursor()
        self.win.project.save()
        self.win.statusBar().showMessage(f"{n} proposed classes. Press 'Apply proposed classes' to use them.", 8000)
        self.win.refresh_all()

    def rename(self):
        names = [n for n in self.selected_names() if n != self.UNASSIGNED]
        if len(names) != 1:
            return QMessageBox.information(self, "Rename", "Select exactly one class.")
        new, ok = QInputDialog.getText(self, "Rename class", f"New name for '{names[0]}':", text=names[0])
        if ok and new.strip() and new.strip() != names[0]:
            try:
                self.win.project.rename_class(names[0], new.strip())
                for it in self.win.project.items:
                    if it.label == new.strip():
                        it.manual_label = True
                self.win.project.save()
            except ValueError as e:
                QMessageBox.warning(self, "Rename", str(e))
            self.win.refresh_all()

    def merge(self):
        names = [n for n in self.selected_names() if n != self.UNASSIGNED]
        if len(names) < 2:
            return QMessageBox.information(self, "Merge", "Select two or more classes (Ctrl+click).")
        into, ok = QInputDialog.getItem(self, "Merge classes", "Name of the merged class:", names, 0, True)
        if ok and into.strip():
            try:
                self.win.project.merge_classes(names, into.strip())
            except ValueError as e:
                QMessageBox.warning(self, "Merge", str(e))
            self.win.refresh_all()

    def split(self):
        names = [n for n in self.selected_names() if n not in (self.UNASSIGNED, BACKGROUND)]
        res = self.win.result
        if len(names) != 1 or res is None:
            return QMessageBox.information(self, "Split", "Run Analyze, then select exactly one object class.")
        k, ok = QInputDialog.getInt(self, "Split class", f"Split '{names[0]}' into how many groups?", 2, 2, 20)
        if not ok:
            return
        from .analysis import cluster, _reduce
        p = self.win.project
        rows = [r for r, i in enumerate(res.idxs) if p.items[i].label == names[0]]
        if len(rows) < k + 1:
            return QMessageBox.information(self, "Split", "Not enough analyzed samples in this class. Run Analyze again.")
        lab = cluster(_reduce(res.X[rows]), "kmeans", k)
        for r, l in zip(rows, lab):
            it = p.items[res.idxs[r]]
            it.label, it.manual_label = f"{names[0]}_{l + 1}", True
        p.save()
        self.win.refresh_all()

    def move_sel(self):
        idxs = self.grid.selected_idxs()
        if not idxs:
            return QMessageBox.information(self, "Move", "Select images in the grid first (Ctrl/Shift+click).")
        names = list(self.win.project.classes()) + ["New class…"]
        name, ok = QInputDialog.getItem(self, "Move images", f"Move {len(idxs)} images to:", names, 0, False)
        if ok:
            if name == "New class…":
                self.win.move_items_new(idxs)
            else:
                self.win.move_items(idxs, name)


# ========================================================================= map
class MapView(QGraphicsView):
    """2D map of all samples: close dots look alike. Hover a dot to see it, double-click to annotate."""
    PREVIEW = 260

    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)
        self.color_by = "label"
        self._hover = None
        self._big: Dict[str, QPixmap] = {}
        self.popup = QWidget(None, Qt.ToolTip | Qt.FramelessWindowHint)
        self.popup.setStyleSheet("background:white;color:black")
        pl = QVBoxLayout(self.popup)
        pl.setContentsMargins(6, 6, 6, 6)
        self.pimg, self.pcap = QLabel(), QLabel()
        self.pcap.setMaximumWidth(self.PREVIEW + 40)
        self.pcap.setWordWrap(True)
        pl.addWidget(self.pimg)
        pl.addWidget(self.pcap)
        self.popup.hide()

    def refresh(self):
        sc = self.scene()
        sc.clear()
        res, p = self.win.result, self.win.project
        if res is None or len(res.coords) == 0:
            sc.addText("Run Analyze to see the map.")
            return
        xy = res.coords
        x0, x1 = xy[:, 0].min(), xy[:, 0].max()
        y0, y1 = xy[:, 1].min(), xy[:, 1].max()
        names = list(p.classes())
        for name in {it.proposed for it in p.items if it.proposed}:
            if name not in names:
                names.append(name)
        for (x, y), i in zip(xy, res.idxs):
            it = p.items[i]
            lab = (it.label or it.proposed) if self.color_by == "label" else it.proposed
            px = 900 * (x - x0) / max(x1 - x0, 1e-9)
            py = 650 * (y - y0) / max(y1 - y0, 1e-9)
            d = QGraphicsEllipseItem(px - 4, py - 4, 8, 8)
            c = class_color(lab, names)
            d.setBrush(QBrush(c))
            d.setPen(QPen(c.darker(140) if it.status != BG else QColor("black"), 1))
            d.setData(0, i)
            sc.addItem(d)
        shown = [n for n in names if any((p.items[i].label or p.items[i].proposed) == n for i in res.idxs)]
        for k, name in enumerate(shown):
            y = 10 + 22 * k
            dot = sc.addEllipse(940, y + 4, 10, 10, QPen(Qt.NoPen), QBrush(class_color(name, names)))
            t = sc.addText(name)
            t.setPos(956, y - 4)
        hint = sc.addText("Close dots look alike. Hover a dot to see the image, double-click to open it, wheel to zoom.")
        hint.setDefaultTextColor(QColor("#777"))
        hint.setPos(0, 670)
        self.fitInView(sc.itemsBoundingRect().adjusted(-20, -20, 20, 20), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)

    def mouseDoubleClickEvent(self, e):
        item = self.itemAt(e.pos())
        if isinstance(item, QGraphicsEllipseItem):
            self.popup.hide()
            self.win.open_in_annotator(item.data(0))

    def mouseMoveEvent(self, e):
        super().mouseMoveEvent(e)
        item = self.itemAt(e.pos())
        if not isinstance(item, QGraphicsEllipseItem):
            if self._hover is not None:
                self._hover = None
                self.popup.hide()
            return
        i = item.data(0)
        if i != self._hover:
            self._hover = i
            it = self.win.project.items[i]
            key = item_key(it)
            pix = self._big.get(key)
            if pix is None:
                try:
                    im = crop_item(self.win.project, it)
                    im.thumbnail((self.PREVIEW, self.PREVIEW))
                    pix = pil_to_pixmap(im)
                except Exception:
                    pix = QPixmap(64, 64)
                    pix.fill(QColor("#550000"))
                self._big[key] = pix
            res = self.win.result
            why = res.low_conf.get(i) if res is not None else None
            cap = f"<b>{it.label or '(no class)'}</b> &middot; proposed {it.proposed or '-'}<br>{it.file}"
            if why:
                cap += f"<br><span style='color:#c0392b'>low confidence: {why}</span>"
            self.pimg.setPixmap(pix)
            self.pcap.setText(cap)
            self.popup.adjustSize()
        g = e.globalPos()
        self.popup.move(g.x() + 18, g.y() + 18)
        self.popup.show()

    def leaveEvent(self, e):
        self._hover = None
        self.popup.hide()
        super().leaveEvent(e)


# ===================================================================== warnings
class WarningsPanel(QWidget):
    KIND_TEXT = {"imbalance": "Class balance", "info": "General", "merge": "Classes that look alike",
                 "split": "Classes with sub-groups", "look": "Overrepresented looks", "outlier": "Outliers",
                 "neighbours": "Possibly mislabeled / hard negatives", "duplicate": "Near-duplicates",
                 "box": "Odd boxes"}

    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Warning", "Images"])
        self.tree.setColumnWidth(0, 520)
        self.tree.itemSelectionChanged.connect(self._show)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.grid = ThumbGrid(win)
        b_dismiss = QPushButton("Dismiss warning (keep as is)")
        b_dismiss.clicked.connect(self.dismiss)
        b_excl = QPushButton("Exclude selected images")
        b_excl.clicked.connect(lambda: self.win.exclude_items(self.grid.selected_idxs()))
        right = QVBoxLayout()
        right.addWidget(self.detail)
        right.addWidget(self.grid, 1)
        r2 = QHBoxLayout()
        r2.addWidget(b_dismiss)
        r2.addWidget(b_excl)
        right.addLayout(r2)
        rw = QWidget()
        rw.setLayout(right)
        sp = QSplitter()
        sp.addWidget(self.tree)
        sp.addWidget(rw)
        sp.setSizes([560, 740])
        QVBoxLayout(self).addWidget(sp)

    def refresh(self):
        self.tree.clear()
        res = self.win.result
        if res is None:
            return
        groups: Dict[str, QTreeWidgetItem] = {}
        dismissed = set(self.win.project.dismissed)
        for w in res.warnings:
            if w.id in dismissed:
                continue
            g = groups.get(w.kind)
            if g is None:
                g = QTreeWidgetItem([self.KIND_TEXT.get(w.kind, w.kind), ""])
                f = g.font(0)
                f.setBold(True)
                g.setFont(0, f)
                groups[w.kind] = g
                self.tree.addTopLevelItem(g)
            ti = QTreeWidgetItem([w.title, str(len(w.items)) if w.items else ""])
            ti.setData(0, Qt.UserRole, w)
            ti.setToolTip(0, w.detail)
            if w.severity == 3:
                ti.setForeground(0, QColor("#c23b3b"))
            g.addChild(ti)
        for g in groups.values():
            g.setText(1, str(g.childCount()))
            g.setExpanded(g.childCount() <= 15)

    def _current(self):
        sel = self.tree.selectedItems()
        return sel[0].data(0, Qt.UserRole) if sel else None

    def _show(self):
        w = self._current()
        if w is None:
            self.detail.setText("")
            self.grid.clear()
            return
        self.detail.setText(f"<b>{w.title}</b><br>{w.detail}<br><i>Double-click an image to open it; "
                            f"right-click to move or exclude.</i>")
        self.grid.show_items(w.items)

    def dismiss(self):
        w = self._current()
        if w:
            self.win.project.dismissed.append(w.id)
            self.win.project.save()
            sel = self.tree.selectedItems()[0]
            sel.parent().removeChild(sel)


# ===================================================================== worker
class Worker(QObject):
    progress = pyqtSignal(int, int, str)
    log = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, project: Project, job: str):
        super().__init__()
        self.project, self.job = project, job
        self.stop = False

    def run(self):
        try:
            p = self.project
            if self.job == "analyze":
                idxs = [i for i, it in enumerate(p.items) if it.is_labeled]
                if len(idxs) < 3:
                    raise ValueError("Label at least a few images first.")
                backend, X = compute_features(p, idxs, progress=self.progress.emit,
                                              should_stop=lambda: self.stop, log=self.log.emit)
                self.done.emit(analyze(p, idxs, X, backend, progress=self.progress.emit))
            else:
                self.done.emit(export(p, self.job_result, progress=self.progress.emit, log=self.log.emit,
                                      opt=getattr(self, "job_opt", None)))
        except InterruptedError:
            self.failed.emit("Cancelled.")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")


# =================================================================== settings
class SettingsDialog(QDialog):
    def __init__(self, parent, st: store.Settings):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.st = st
        f = QFormLayout(self)
        self.every = QSpinBox()
        self.every.setRange(0, 100000)
        self.every.setValue(st.analyze_every)
        self.every.setSpecialValueText("off")
        self.backend = QComboBox()
        self.backend.addItems(["auto", "dinov2", "resnet50", "simple"])
        self.backend.setCurrentText(st.backend)
        self.pad = QDoubleSpinBox()
        self.pad.setRange(0, 1)
        self.pad.setSingleStep(0.05)
        self.pad.setValue(st.crop_padding)
        self.dup = QDoubleSpinBox()
        self.dup.setRange(0.5, 1.0)
        self.dup.setDecimals(3)
        self.dup.setSingleStep(0.005)
        self.dup.setValue(st.dup_threshold)
        f.addRow("Auto-analyze after N new labels", self.every)
        f.addRow("Feature model", self.backend)
        f.addRow("Margin around a box when cropping (fraction)", self.pad)
        f.addRow("Near-duplicate similarity", self.dup)
        f.addRow(QLabel("<i>Export options are in the Export window.</i>"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def apply(self):
        st = self.st
        st.analyze_every = self.every.value()
        st.backend = self.backend.currentText()
        st.crop_padding = self.pad.value()
        st.dup_threshold = self.dup.value()


class ExportDialog(QDialog):
    """Every export option in one window. The choices are saved with the project."""
    MODES = [("full", "Whole images (what the model is trained on)"), ("crop", "Box crops"),
             ("both", "Both (two export folders)")]
    LAYOUTS = [("split_class", "train / val / test  >  class folders"), ("class", "One folder per class"),
               ("flat", "All images in one folder")]

    def __init__(self, win: "MainWindow"):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Export dataset")
        self.resize(800, 820)
        p = win.project
        o = self.opt = export_options(p)
        tabs = QTabWidget()

        # ---------------------------------------------------------- images
        t1 = QWidget()
        f = QFormLayout(t1)
        self.folder = QLineEdit(o["folder"])
        self.mode = QComboBox()
        for k, txt in self.MODES:
            self.mode.addItem(txt, k)
        self.mode.setCurrentIndex([k for k, _ in self.MODES].index(o["image_mode"]))
        self.layout_ = QComboBox()
        for k, txt in self.LAYOUTS:
            self.layout_.addItem(txt, k)
        self.layout_.setCurrentIndex([k for k, _ in self.LAYOUTS].index(o["layout"]))
        self.prefix = QLineEdit(o["prefix"])
        self.suffix = QLineEdit(o["suffix"])
        self.example = QLabel()
        self.example.setStyleSheet("color:#555")
        self.copy = QCheckBox("Copy whole images unchanged (no re-compression) when not resizing")
        self.copy.setChecked(o["copy_original"])
        self.resize_ = QSpinBox()
        self.resize_.setRange(0, 4096)
        self.resize_.setSpecialValueText("keep original size")
        self.resize_.setValue(o["resize"])
        f.addRow("Export folder (inside output folder)", self.folder)
        f.addRow("Images", self.mode)
        f.addRow("Folder layout", self.layout_)
        f.addRow("File name prefix", self.prefix)
        f.addRow("File name suffix", self.suffix)
        f.addRow("", QLabel("<small>You can use {class}, {split} and {n} (running number) in prefix and suffix.</small>"))
        f.addRow("Example", self.example)
        f.addRow("Resize to square (px)", self.resize_)
        f.addRow("", self.copy)
        tabs.addTab(t1, "Images")

        # ---------------------------------------------------- classes, split
        t2 = QWidget()
        v = QVBoxLayout(t2)
        self.use_split = QCheckBox("Split into train / val / test (near-duplicates always stay in the same part)")
        self.use_split.setChecked(o["use_split"])
        row = QHBoxLayout()
        self.ratios = []
        for name, val in zip(("train", "val", "test"), o["ratios"]):
            s = QDoubleSpinBox()
            s.setRange(0, 1)
            s.setSingleStep(0.05)
            s.setValue(val)
            row.addWidget(QLabel(name))
            row.addWidget(s)
            self.ratios.append(s)
        row.addStretch(1)
        v.addWidget(self.use_split)
        v.addLayout(row)
        v.addWidget(QLabel("Classes to export (untick to leave a class out, e.g. low_confidence):"))
        self.class_list = QListWidget()
        for name, n in p.classes().items():
            li = QListWidgetItem(f"{name}   ({n})")
            li.setData(Qt.UserRole, name)
            li.setFlags(li.flags() | Qt.ItemIsUserCheckable)
            li.setCheckState(Qt.Unchecked if name in o["excluded_classes"] else Qt.Checked)
            self.class_list.addItem(li)
        v.addWidget(self.class_list, 1)
        un = len(p.unassigned())
        if un:
            v.addWidget(QLabel(f"<i>{un} samples have no class yet and are not exported.</i>"))
        tabs.addTab(t2, "Classes and split")

        # ----------------------------------------------------- label files
        t3 = QWidget()
        v3 = QVBoxLayout(t3)
        self.csv = QCheckBox("labels.csv (every field)")
        self.txt = QCheckBox("classes.txt")
        self.rep = QCheckBox("report.html (in the output folder)")
        for cb, k in ((self.csv, "csv"), (self.txt, "classes_txt"), (self.rep, "report")):
            cb.setChecked(o[k])
            v3.addWidget(cb)
        gj = QGroupBox("JSON file")
        gj.setCheckable(True)
        gj.setChecked(o["json"])
        self.json_box = gj
        lj = QFormLayout(gj)
        self.json_name = QLineEdit(o["json_name"])
        self.json_struct = QComboBox()
        for k, txt in JSON_STRUCTURES.items():
            self.json_struct.addItem(f"{k}:  {txt}", k)
        self.json_struct.setCurrentIndex(list(JSON_STRUCTURES).index(o["json_structure"]))
        self.fields = QTableWidget(len(EXPORT_FIELDS), 3)
        self.fields.setHorizontalHeaderLabels(["Field", "Key name in JSON", "Meaning"])
        self.fields.verticalHeader().setVisible(False)
        for r, (fname, desc) in enumerate(EXPORT_FIELDS.items()):
            inc, key = o["json_fields"].get(fname, [False, fname])
            a = QTableWidgetItem(fname)
            a.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            a.setCheckState(Qt.Checked if inc else Qt.Unchecked)
            b = QTableWidgetItem(key)
            c = QTableWidgetItem(desc)
            c.setFlags(Qt.ItemIsEnabled)
            self.fields.setItem(r, 0, a)
            self.fields.setItem(r, 1, b)
            self.fields.setItem(r, 2, c)
        self.fields.resizeColumnsToContents()
        self.fields.setMinimumHeight(240)
        self.fields.horizontalHeader().setStretchLastSection(True)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(130)
        lj.addRow("File name", self.json_name)
        lj.addRow("Structure", self.json_struct)
        lj.addRow(QLabel("Tick the fields to include; edit a key name to rename it:"))
        lj.addRow(self.fields)
        lj.addRow("Preview", self.preview)
        v3.addWidget(gj, 1)
        gv = QGroupBox("Google Vertex AI import files (image classification)")
        lv = QFormLayout(gv)
        self.vcsv = QCheckBox("vertex_import.csv")
        self.vcsv.setChecked(o["vertex_csv"])
        self.vjsonl = QCheckBox("vertex_import.jsonl")
        self.vjsonl.setChecked(o["vertex_jsonl"])
        self.gcs = QLineEdit(o["gcs_prefix"])
        lv.addRow(self.vcsv, self.vjsonl)
        lv.addRow("Cloud Storage folder you will upload the export folder to", self.gcs)
        v3.addWidget(gv)
        tabs.addTab(t3, "Label files")

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(bb)

        for w in (self.prefix, self.suffix, self.json_name):
            w.textChanged.connect(self._update)
        for w in (self.mode, self.layout_, self.json_struct):
            w.currentIndexChanged.connect(self._update)
        self.fields.itemChanged.connect(self._update)
        self.use_split.toggled.connect(self._update)
        self.copy.toggled.connect(self._update)
        self.resize_.valueChanged.connect(self._update)
        self._update()

    def collect(self) -> dict:
        o = dict(self.opt)
        o.update({
            "folder": self.folder.text().strip() or "dataset",
            "image_mode": self.mode.currentData(), "layout": self.layout_.currentData(),
            "prefix": self.prefix.text(), "suffix": self.suffix.text(),
            "copy_original": self.copy.isChecked(), "resize": self.resize_.value(),
            "use_split": self.use_split.isChecked(), "ratios": [s.value() for s in self.ratios],
            "excluded_classes": [self.class_list.item(r).data(Qt.UserRole) for r in range(self.class_list.count())
                                 if self.class_list.item(r).checkState() != Qt.Checked],
            "csv": self.csv.isChecked(), "classes_txt": self.txt.isChecked(), "report": self.rep.isChecked(),
            "json": self.json_box.isChecked(), "json_name": self.json_name.text().strip() or "labels.json",
            "json_structure": self.json_struct.currentData(),
            "json_fields": {self.fields.item(r, 0).text(): [self.fields.item(r, 0).checkState() == Qt.Checked,
                                                            self.fields.item(r, 1).text().strip()]
                            for r in range(self.fields.rowCount())},
            "vertex_csv": self.vcsv.isChecked(), "vertex_jsonl": self.vjsonl.isChecked(),
            "gcs_prefix": self.gcs.text().strip(),
        })
        return o

    def _sample_rows(self, o):
        p = self.win.project
        rows = []
        for n, it in enumerate([it for it in p.items if it.in_dataset][:2], 1):
            sp = "train" if o["use_split"] else ""
            stem, ext = os.path.splitext(it.file.replace("/", "__"))
            keep = o["image_mode"] != "crop" and o["copy_original"] and not o["resize"]
            name = fill_name(o["prefix"], it.label, sp, n) + stem + fill_name(o["suffix"], it.label, sp, n)
            name += ext.lower() if keep else ".jpg"
            path = (f"{sp}/{it.label}/{name}" if o["layout"] == "split_class" and sp else
                    f"{it.label}/{name}" if o["layout"] != "flat" else name)
            w, h = it.size or [0, 0]
            rows.append({"filename": name, "path": path, "label": it.label, "split": sp, "file": it.file,
                         "source": p.abspath(it), "status": it.status, "box": it.roi or [0, 0, w, h],
                         "image_w": w, "image_h": h, "dup_group": "", "proposed": it.proposed or "",
                         "low_confidence": ""})
        return rows

    def _update(self, *_):
        o = self.collect()
        rows = self._sample_rows(o)
        self.example.setText(rows[0]["path"] if rows else "(no labeled images yet)")
        if rows:
            txt = make_json(rows, sorted({r["label"] for r in rows}), o)
            self.preview.setPlainText(txt[:1500])


# ================================================================ main window
class MainWindow(QMainWindow):
    def __init__(self, image_dir: Optional[str] = None, output_dir: Optional[str] = None):
        super().__init__()
        self.setWindowTitle("ROI Labeler")
        self.resize(1400, 900)
        self.project: Optional[Project] = None
        self.result: Optional[Result] = None
        self.new_labels = 0
        self._thumbs: Dict[str, QPixmap] = {}
        self._thread: Optional[QThread] = None
        self._worker: Optional[Worker] = None

        self.tabs = QTabWidget()
        self.annotate = AnnotatePanel(self)
        self.classes = ClassesPanel(self)
        self.map = MapView(self)
        self.warnings = WarningsPanel(self)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.tabs.addTab(self.annotate, "1 Annotate")
        self.tabs.addTab(self.classes, "2 Classes")
        self.tabs.addTab(self.map, "3 Map")
        self.tabs.addTab(self.warnings, "4 Warnings")
        self.tabs.addTab(self.logbox, "Log")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.setCentralWidget(self.tabs)
        self.annotate.changed.connect(self._labeled)

        tb = QToolBar()
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction("Open folders…", self.choose_folders)
        tb.addAction("Rescan folder", self.rescan)
        tb.addAction("All unlabeled = whole image", self.all_whole)
        tb.addSeparator()
        self.a_analyze = tb.addAction("Analyze now", self.run_analyze)
        self.a_export = tb.addAction("Export dataset…", self.run_export)
        tb.addAction("Open output folder", self.open_output)
        tb.addSeparator()
        tb.addAction("Settings…", self.settings)
        self.prog = QProgressBar()
        self.prog.setMaximumWidth(260)
        self.prog.hide()
        self.cancel = QPushButton("Cancel")
        self.cancel.hide()
        self.cancel.clicked.connect(self._cancel)
        self.statusBar().addPermanentWidget(self.prog)
        self.statusBar().addPermanentWidget(self.cancel)
        QShortcut(QKeySequence.Undo, self, self.undo)

        QTimer.singleShot(0, self._check_packages)
        if image_dir and output_dir:
            QTimer.singleShot(0, lambda: self.load(image_dir, output_dir))
        else:
            QTimer.singleShot(0, self.choose_folders)

    def _check_packages(self):
        miss = missing_packages()
        if miss:
            self.log("Missing optional packages: " + ", ".join(miss) + "\n" + install_hint(miss))
            QMessageBox.information(
                self, "Optional packages missing",
                "Missing: " + ", ".join(miss) + ".\nLabeling works without them; class proposals work too, "
                "but are much better with PyTorch, and scikit-learn adds HDBSCAN and a better map.\n\n"
                + install_hint(miss) + "\n\n(This text is also in the Log tab, to copy.)")

    # ------------------------------------------------------------ project
    def choose_folders(self):
        qs = QSettings("roi_labeler", "roi_labeler")
        img = QFileDialog.getExistingDirectory(self, "1/2  Folder with your images", qs.value("image_dir", ""))
        if not img:
            return
        out = QFileDialog.getExistingDirectory(self, "2/2  Output folder (labels, dataset, report)",
                                               qs.value("output_dir", os.path.join(img, "..")))
        if not out:
            return
        qs.setValue("image_dir", img)
        qs.setValue("output_dir", out)
        self.load(img, out)

    def load(self, image_dir: str, output_dir: str):
        if os.path.abspath(output_dir) == os.path.abspath(image_dir):
            output_dir = os.path.join(image_dir, "_roi_labeler_output")
        try:
            self.project = Project.open(image_dir, output_dir)
        except Exception as e:
            return QMessageBox.critical(self, "Open", f"Could not open the project:\n{e}")
        if not self.project.items:
            QMessageBox.warning(self, "Open", "No images (jpg, png, bmp, tif, webp) found in that folder.")
            return
        self.result = None
        self._thumbs.clear()
        self.setWindowTitle(f"ROI Labeler — {image_dir}")
        self.log(f"Opened {len(self.project.items)} images. Output: {self.project.output_dir}")
        self.annotate.show_item(self.project.current)
        self.tabs.setCurrentIndex(0)
        if any(it.proposed for it in self.project.items) and self.project.counts()[BOX] + self.project.counts()[WHOLE] >= 3:
            self.statusBar().showMessage("Resumed. Press 'Analyze now' to refresh classes and warnings.", 8000)

    def all_whole(self):
        if not self.project:
            return
        n = sum(it.status in (TODO, SKIP) for it in self.project.items)
        if not n:
            return QMessageBox.information(self, "Whole image", "Every image is already labeled.")
        r = QMessageBox.question(
            self, "Whole image",
            f"Your images are already cropped tiles?\n\nThis marks all {n} unlabeled images as 'whole image' "
            f"(the whole tile is the sample), so you can press 'Analyze now' and get proposed classes right away.\n"
            f"Background tiles: mark them with B first, or move them to Background later in the Classes tab.")
        if r == QMessageBox.Yes:
            self.project.set_all_whole()
            self.refresh_all()
            self.statusBar().showMessage(f"{n} images marked as whole image. Press 'Analyze now'.", 10000)

    def rescan(self):
        if self.project:
            n = self.project.rescan()
            self.project.save()
            self.log(f"Rescan: {n} new images.")
            self.annotate.refresh_info()

    def open_output(self):
        if self.project:
            from PyQt5.QtGui import QDesktopServices
            from PyQt5.QtCore import QUrl
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.project.output_dir))

    def settings(self):
        if not self.project:
            return
        d = SettingsDialog(self, self.project.settings)
        if d.exec_():
            d.apply()
            self.project.save()
            self._thumbs.clear()

    def log(self, msg: str):
        self.logbox.appendPlainText(msg)

    # ----------------------------------------------------------- helpers
    def thumb(self, i: int) -> QPixmap:
        it = self.project.items[i]
        key = item_key(it)
        pix = self._thumbs.get(key)
        if pix is None:
            try:
                im = crop_item(self.project, it)
                im.thumbnail((ThumbGrid.SIZE, ThumbGrid.SIZE))
                pix = pil_to_pixmap(im)
            except Exception:
                pix = QPixmap(ThumbGrid.SIZE, ThumbGrid.SIZE)
                pix.fill(QColor("#550000"))
            self._thumbs[key] = pix
        return pix

    def open_in_annotator(self, i: int):
        self.tabs.setCurrentIndex(0)
        self.annotate.only_todo.setChecked(False)
        self.annotate.show_item(i)

    def move_items(self, idxs, name):
        self.project.move_items(idxs, name)
        self.refresh_all()

    def move_items_new(self, idxs):
        name, ok = QInputDialog.getText(self, "New class", "Class name:")
        if ok and name.strip():
            self.move_items(idxs, name.strip())

    def exclude_items(self, idxs):
        for i in idxs:
            self.project.items[i].status = EXCLUDED
        self.project.save()
        self.refresh_all()

    def apply_proposal(self, overwrite: bool):
        if self.result is None:
            return QMessageBox.information(self, "Apply", "Run Analyze first.")
        self.project.apply_proposal(overwrite)
        self.refresh_all()

    def undo(self):
        if self.project:
            i = self.project.undo()
            if i is not None:
                self.tabs.setCurrentIndex(0)
                self.annotate.show_item(i)

    def refresh_all(self):
        if not self.project:
            return
        self.annotate.refresh_info()
        self.classes.refresh()
        w = self.tabs.currentWidget()
        if w is self.map:
            self.map.refresh()
        if w is self.warnings:
            self.warnings.refresh()

    def _tab_changed(self, n):
        self.map.popup.hide()
        if not self.project:
            return
        w = self.tabs.widget(n)
        if w is self.classes:
            self.classes.refresh()
        elif w is self.map:
            self.map.refresh()
        elif w is self.warnings:
            self.warnings.refresh()
        elif w is self.annotate:
            self.annotate.refresh_info()

    def _labeled(self, _i):
        self.new_labels += 1
        every = self.project.settings.analyze_every
        if every and self.new_labels >= every and self._thread is None:
            self.statusBar().showMessage(f"{self.new_labels} new labels: analyzing in the background…", 5000)
            self.run_analyze(quiet=True)

    # ------------------------------------------------------------ background jobs
    def _start(self, job: str, on_done):
        if self._thread is not None:
            return self.statusBar().showMessage("Already working, please wait.", 4000)
        self.project.save()
        self._thread = QThread(self)
        self._worker = Worker(self.project, job)
        self._worker.job_result = self.result
        self._worker.job_opt = getattr(self, "_export_opt", None)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._progress)
        self._worker.log.connect(self.log)
        self._worker.done.connect(on_done)
        self._worker.failed.connect(self._failed)
        self._worker.done.connect(self._finish)
        self._worker.failed.connect(self._finish)
        self.prog.show()
        self.cancel.setVisible(job == "analyze")
        self.a_analyze.setEnabled(False)
        self.a_export.setEnabled(False)
        self._thread.start()

    def _progress(self, i, n, msg):
        self.prog.setMaximum(max(1, n))
        self.prog.setValue(i)
        self.prog.setFormat(f"{msg}: %v/%m")

    def _finish(self, *_):
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self._worker = None
        self.prog.hide()
        self.cancel.hide()
        self.a_analyze.setEnabled(True)
        self.a_export.setEnabled(True)

    def _cancel(self):
        if self._worker:
            self._worker.stop = True

    def _failed(self, msg):
        self.log(msg)
        QMessageBox.warning(self, "Problem", msg.split("\n\n")[0] + "\n\nDetails are in the Log tab.")

    def run_analyze(self, quiet=False):
        if not self.project:
            return
        self._quiet = quiet
        self._start("analyze", self._analyzed)

    def _analyzed(self, res: Result):
        self.result = res
        self.new_labels = 0
        self.project.save()
        un = len(self.project.unassigned())
        self.log(f"Analysis ({res.backend}): {res.n_proposed} proposed classes, {len(res.warnings)} warnings.")
        if res.backend == "simple" and not getattr(self, "_warned_simple", False):
            self._warned_simple = True
            QMessageBox.warning(self, "Basic features only",
                                "PyTorch is not installed, so the app used basic colour/texture features. "
                                "Class proposals will be much better with it.\n\n" + install_hint(["torch"]))
        self.statusBar().showMessage(
            f"Analysis done: {res.n_proposed} proposed classes, {len(res.warnings)} warnings.", 10000)
        self.refresh_all()
        if not getattr(self, "_quiet", False):
            if un:
                r = QMessageBox.question(self, "Analysis done",
                                         f"{res.n_proposed} object classes proposed and {len(res.warnings)} warnings.\n\n"
                                         f"{un} samples have no class yet. Give them their proposed class now?\n"
                                         f"(You can rearrange everything in the Classes tab afterwards.)")
                if r == QMessageBox.Yes:
                    self.project.apply_proposal(False)
                    self.refresh_all()
            self.tabs.setCurrentWidget(self.classes)

    def run_export(self):
        if not self.project:
            return
        d = ExportDialog(self)
        if not d.exec_():
            return
        self._export_opt = d.collect()
        self.project.settings.export = self._export_opt
        self.project.save()
        self._start("export", self._exported)

    def _exported(self, msg: str):
        self.log(msg)
        QMessageBox.information(self, "Export done", msg + "\n\nOpen report.html in the output folder for the summary.")

    def closeEvent(self, e):
        if self._worker:
            self._worker.stop = True
        if self._thread:
            self._thread.quit()
            self._thread.wait(5000)
        if self.project:
            self.project.save()
        super().closeEvent(e)
