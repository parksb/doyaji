class HashDict[V]:
    d: dict[int, V]

    def __init__(self):
        self.d = {}

    def is_empty(self):
        return len(self.d) == 0

    def __getitem__(self, k: str | V):
        return self.d[hash(k)]

    def __setitem__(self, k: str | V, v: V):
        self.d[hash(k)] = v

    def __delitem__(self, k: str | V):
        del self.d[hash(k)]

    def __contains__(self, k: str | V):
        return hash(k) in self.d

    def __iter__(self):
        return iter(self.d.values())

    def __len__(self):
        return len(self.d)

    def __str__(self):
        return str(self.d)

    def __repr__(self):
        return self.__str__()

    def keys(self):
        return self.d.keys()

    def values(self):
        return self.d.values()

    def items(self):
        return self.d.items()
