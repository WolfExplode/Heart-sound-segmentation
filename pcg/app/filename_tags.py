"""The filename tags the user keeps in the Run toolbar: toggle, add with +, drag to reorder, right-click to delete."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from pcg import batch

from .state import Settings


class _WrapLayout(QtWidgets.QLayout):
    """Right-aligned items that wrap onto more lines when they run out of width."""

    def __init__(self, parent: QtWidgets.QWidget, spacing: int):
        super().__init__(parent)
        self._items: List[QtWidgets.QLayoutItem] = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self) -> QtCore.Qt.Orientation:
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(QtCore.QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QtCore.QRect) -> None:
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self) -> QtCore.QSize:
        sizes = [i.sizeHint() for i in self._items if not i.isEmpty()]
        return QtCore.QSize(sum(s.width() for s in sizes) + self.spacing() * max(0, len(sizes) - 1),
                            max((s.height() for s in sizes), default=0))

    def minimumSize(self) -> QtCore.QSize:
        size = QtCore.QSize()
        for i in self._items:
            if not i.isEmpty():
                size = size.expandedTo(i.minimumSize())
        return size

    def _arrange(self, rect: QtCore.QRect, *, move: bool) -> int:
        lines, used = [[]], 0
        for item in self._items:
            if item.isEmpty():
                continue
            width = item.sizeHint().width()
            if lines[-1] and used + self.spacing() + width > rect.width():
                lines.append([])
                used = 0
            used += width + (self.spacing() if lines[-1] else 0)
            lines[-1].append(item)
        y = rect.y()
        for line in lines:
            hints = [i.sizeHint() for i in line]
            height = max((h.height() for h in hints), default=0)
            x = rect.x() + max(0, rect.width() - sum(h.width() for h in hints) - self.spacing() * (len(line) - 1))
            for item, hint in zip(line, hints):
                if move:
                    item.setGeometry(QtCore.QRect(x, y + (height - hint.height()) // 2, hint.width(), hint.height()))
                x += hint.width() + self.spacing()
            y += height + self.spacing()
        return y - self.spacing() - rect.y()


class _TagButton(QtWidgets.QPushButton):
    """A toggle that can be dragged; a drag does not count as a click."""

    dragged = QtCore.Signal(QtCore.QPoint)  # cursor position in the parent
    dropped = QtCore.Signal()

    def __init__(self, text: str):
        super().__init__(text, checkable=True)
        self._pressed_at: Optional[QtCore.QPoint] = None
        self._dragging = False

    def mousePressEvent(self, ev: QtGui.QMouseEvent) -> None:
        super().mousePressEvent(ev)
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self._pressed_at = ev.globalPosition().toPoint()

    def mouseMoveEvent(self, ev: QtGui.QMouseEvent) -> None:
        at = ev.globalPosition().toPoint()
        if (not self._dragging and self._pressed_at is not None
                and (at - self._pressed_at).manhattanLength() >= QtWidgets.QApplication.startDragDistance()):
            self._dragging = True
            self.setDown(False)
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            self.raise_()
        if self._dragging:
            self.dragged.emit(self.parentWidget().mapFromGlobal(at))
        else:
            super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QtGui.QMouseEvent) -> None:
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self._pressed_at = None
            if self._dragging:
                self._dragging = False
                self.unsetCursor()
                self.dropped.emit()
                return
        super().mouseReleaseEvent(ev)


class FilenameTags(QtWidgets.QWidget):
    toggled = QtCore.Signal(str)  # the tag whose button was clicked
    changed = QtCore.Signal()  # a tag was added or deleted

    def __init__(self, settings: Settings, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.settings = settings
        self.buttons: Dict[str, _TagButton] = {}
        policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self._layout = _WrapLayout(self, 6)
        self.field = QtWidgets.QLineEdit(maxLength=60, placeholderText="New tag, then Enter")
        self.field.setFixedWidth(170)
        self.field.returnPressed.connect(self._add)
        QtGui.QShortcut(QtGui.QKeySequence("Esc"), self.field, activated=self._close_field,
                        context=QtCore.Qt.ShortcutContext.WidgetShortcut)
        self.plus = QtWidgets.QPushButton("+", clicked=self._toggle_field)
        self.plus.setProperty("tag", True)
        self.plus.setAccessibleName("New filename tag")
        self.plus.setToolTip("Add a tag button: an emoji or any text")
        self._layout.addWidget(self.field)
        self._layout.addWidget(self.plus)
        self.field.hide()
        self._rebuild()

    def _rebuild(self) -> None:
        for b in self.buttons.values():
            self._layout.removeWidget(b)
            b.hide()
            b.deleteLater()
        self.buttons = {}
        for tag in self.settings.filename_tags:
            b = _TagButton(tag.replace("&", "&&"))
            b.setProperty("tag", True)
            b.setAccessibleName(f"{tag} in filename")
            b.setToolTip(f"Add {tag} to the selected filenames, or remove it if they all have it.\n"
                         "Drag to move this button, right-click to delete it.")
            b.clicked.connect(lambda _checked=False, t=tag: self.toggled.emit(t))
            b.dragged.connect(lambda pos, t=tag: self._drag(t, pos))
            b.dropped.connect(self._save_order)
            b.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, t=tag, b=b: self.menu(t).popup(b.mapToGlobal(pos)))
            self.buttons[tag] = b
            self._layout.addWidget(b)
        self._keep_last(self.field, self.plus)

    def _keep_last(self, *widgets: QtWidgets.QWidget) -> None:
        for w in widgets:
            self._layout.removeWidget(w)
            self._layout.addWidget(w)

    def _drag(self, tag: str, pos: QtCore.QPoint) -> None:
        """Move *tag* to where the cursor is; the others make room at once."""
        y = min(max(pos.y(), 0), self.height() - 1)

        def precedes(b: QtWidgets.QWidget) -> bool:
            g = b.geometry()
            return g.bottom() < y or (g.top() <= y and g.center().x() < pos.x())

        order = [t for t in self.buttons if t != tag]
        order.insert(sum(precedes(self.buttons[t]) for t in order), tag)
        if order != list(self.buttons):
            self.buttons = {t: self.buttons[t] for t in order}
            self._keep_last(*self.buttons.values(), self.field, self.plus)
            self._layout.activate()  # the next move compares with the new positions

    def _save_order(self) -> None:
        self.settings.filename_tags = list(self.buttons)

    def menu(self, tag: str) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self)
        menu.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.addAction("Delete tag button", lambda: self.delete(tag))
        return menu

    def delete(self, tag: str) -> None:
        """Remove the button only; filenames keep the tag."""
        self.settings.filename_tags = [t for t in self.settings.filename_tags if t != tag]
        self._rebuild()
        self.changed.emit()

    def show_state(self, checked: Callable[[str], bool]) -> None:
        for tag, b in self.buttons.items():
            b.setChecked(checked(tag))

    def _toggle_field(self) -> None:
        if self.field.isHidden():
            self.field.show()
            self.field.setFocus()
        else:
            self._close_field()

    def _close_field(self) -> None:
        self.field.clear()
        self.field.hide()

    def _add(self) -> None:
        tag = " ".join(self.field.text().split())
        why = batch.tag_problem(tag) or ("You already have this tag" if tag in self.buttons else "")
        if why:
            QtWidgets.QToolTip.showText(self.field.mapToGlobal(QtCore.QPoint(0, self.field.height())), why, self.field)
            return
        self.settings.filename_tags = [*self.settings.filename_tags, tag]
        self._close_field()
        self._rebuild()
        self.changed.emit()
