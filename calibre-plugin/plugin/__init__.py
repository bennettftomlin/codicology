"""
Codicology OCR, a Calibre plugin: hands a book's PDF to the codicology
pipeline and files the EPUB back into the library. The pipeline is not
bundled (torch and OpenCV have no wheels for Calibre's Python), so it runs
from its own environment as a subprocess.
"""
from calibre.customize import InterfaceActionBase

__version__ = (0, 1, 0)


class CodicologyOCRPlugin(InterfaceActionBase):
    name = 'Codicology OCR'
    description = ('Convert a PDF to a well-made EPUB with the codicology '
                   'pipeline: OCR, printed page numbers, linked notes, and '
                   'a completeness check after every build')
    supported_platforms = ['osx']      # linux, windows once D6 escalates
    author = 'Bennett Tomlin'
    version = __version__
    minimum_calibre_version = (6, 0, 0)
    icon = 'images/icon.png'

    actual_plugin = 'calibre_plugins.codicology_ocr.ui:CodicologyOCRAction'

    def is_customizable(self):
        return True

    def config_widget(self):
        from calibre_plugins.codicology_ocr.config import ConfigWidget
        return ConfigWidget()

    def save_settings(self, config_widget):
        config_widget.save_settings()
