"""Pure V90 native cache admission policy; no CUDA or allocator operations."""

GIB = 1024**3
RAM_RESERVE = 1536 * 1024**2
SOFT_AVAILABLE = 4 * GIB
CACHE_CAP = 6 * GIB


class Admission:
    """One-way admission freeze for this sample generation.

    Existing native pins are never evicted or modified here. A denial asks
    the reviewed native caller to retain its ordinary no-pin transfer path.
    """

    def __init__(self):
        self.frozen = False
        self.reason = None
        self.denied = 0
        self.denied_bytes = 0
        self.admitted = 0

    def allow(self, available, host_size, request_size):
        if (type(available) is not int or type(host_size) is not int or
                type(request_size) is not int or available < 0 or
                host_size < 0 or request_size <= 0):
            raise RuntimeError('invalid native admission accounting')
        if available < RAM_RESERVE:
            raise RuntimeError('native admission RAM reserve exhausted')
        if not self.frozen:
            if host_size + request_size > CACHE_CAP:
                self.reason = 'cache_cap'
            elif available - request_size < SOFT_AVAILABLE:
                self.reason = 'physical_headroom'
            if self.reason is not None:
                self.frozen = True
        if self.frozen:
            self.denied += 1
            self.denied_bytes += request_size
            return False
        self.admitted += 1
        return True

    def report(self):
        return dict(frozen=self.frozen, reason=self.reason, denied=self.denied,
                    denied_bytes=self.denied_bytes, admitted=self.admitted,
                    cache_cap=CACHE_CAP, soft_available=SOFT_AVAILABLE,
                    hard_reserve=RAM_RESERVE)
