"""The FunUI server: models, memory, jobs. Never owns a project.

Only the server imports torch. The client reaches it through the public API and
never imports anything from here.
"""
