import sys


class ModuleStub:
    def __init__(self, name, value):
        self.name = name
        self.value = value
        self.original = None

    def start(self):
        if self.original is not None:
            raise RuntimeError(f"Module stub already started: {self.name}")
        prefix = self.name + "."
        self.original = {
            key: module
            for key, module in sys.modules.items()
            if key == self.name or key.startswith(prefix)
        }
        sys.modules[self.name] = self.value
        return self.value

    def stop(self):
        if self.original is None:
            return
        prefix = self.name + "."
        for key in tuple(sys.modules):
            if (key == self.name or key.startswith(prefix)) and key not in self.original:
                del sys.modules[key]
        sys.modules.update(self.original)
        self.original = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()


def module_stub(name, value):
    return ModuleStub(name, value)
