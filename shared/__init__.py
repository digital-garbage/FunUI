"""What the FunUI client and the FunUI server both read.

The client has no torch and no GPU code, so nothing in this package may import
torch, the server, `core/` or ComfyUI. A test walks every file here and refuses
such an import. Everything in this package is a contract: the shape other code
relies on, never an implementation.
"""
