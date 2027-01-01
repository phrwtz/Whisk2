"""Invitation metadata for a game hosted in this Python process."""
from dataclasses import dataclass, field
import secrets
import threading
from typing import Callable, Optional
from urllib.parse import urlencode


@dataclass
class Hosting:
    enabled: bool = False
    address: str = ''
    host_key: str = ''
    guest_key: str = ''

    public_starter: Optional[Callable[[], str]] = None
    _start_lock: object = field(default_factory=threading.Lock, repr=False)

    def ensure_address(self):
        with self._start_lock:
            if not self.address:
                if self.public_starter is None:
                    raise RuntimeError('Internet invitations are unavailable. Restart Whisk using its launcher.')
                self.address = self.public_starter().rstrip('/')
        return self.address

    def configure(self, address):
        self.public_starter = None
        self.enabled = True
        self.address = address.rstrip('/')
        self.host_key = secrets.token_urlsafe(24)
        self.guest_key = secrets.token_urlsafe(24)

    @property
    def invitation(self):
        return self.address + '/?' + urlencode({'join':self.guest_key})

    def check(self, payload, is_host):
        key = 'host_key' if is_host else 'invite_key'
        expected = self.host_key if is_host else self.guest_key
        supplied = payload.get(key)
        return isinstance(supplied,str) and secrets.compare_digest(supplied,expected)


hosting = Hosting()
