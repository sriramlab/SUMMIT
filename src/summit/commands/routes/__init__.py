"""One module per feature, each declaring its commands, keywords and routes (see summit.commands.registry).

A new feature adds a module here; the registry imports every module of this package whose name does not start with an
underscore. Modules import no numerical code at the top; builders import what they need when they run.
"""
