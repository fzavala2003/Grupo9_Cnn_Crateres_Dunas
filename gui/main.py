import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont
from main_window import MainWindow

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Clasificador Dunas y Cráteres")
    app.setApplicationDisplayName("Proyecto IA")
    
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()