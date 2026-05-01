"""Backend package initialization with MeCab Windows workaround."""

# Apply MeCab patch immediately on Python startup
# This is needed because MeloTTS imports MeCab in Japanese module
# but MeCab dictionary files are missing on Windows
try:
    import MeCab
    
    _original_tagger_init = MeCab.Tagger.__init__
    
    def _patched_tagger_init(self, args=""):
        """Patched MeCab Tagger init that suppresses dictionary errors on Windows."""
        try:
            _original_tagger_init(self, args)
        except RuntimeError as e:
            # Suppress MeCab initialization errors silently
            # This allows imports to succeed even without proper MeCab setup
            pass
    
    # Apply the patch
    MeCab.Tagger.__init__ = _patched_tagger_init
    
except ImportError:
    # MeCab not installed, skip patching
    pass
except Exception:
    # Unexpected error, skip patching to avoid breaking anything else
    pass
