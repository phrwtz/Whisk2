"""Temporary HTTPS forwarding; game state remains in the host process."""
from collections import deque
from pathlib import Path
import re
import subprocess
import tempfile
import threading


class SshTunnel:
    """HTTPS relay using the system SSH client, with the relay host key pinned.

    Host key fingerprint published at https://localhost.run/docs/security.
    No user SSH configuration, agent, or private keys are used.
    """
    def __init__(self, ssh_binary, port):
        self.binary, self.origin = str(ssh_binary), str(port)
        self.process = None
        self.directory = None
        self.url = None
        self.output = deque(maxlen=20)
        self.ready = threading.Event()

    def start(self, timeout=35):
        self.directory = tempfile.TemporaryDirectory(prefix='whisk-relay-')
        known_hosts = Path(self.directory.name)/'known_hosts'
        known_hosts.write_text('localhost.run ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILVqOuSMnyeGDVO1lG6EaG5In/dXABCchhmHKkuRU2s9\n')
        self.process = subprocess.Popen([
            self.binary, '-F', '/dev/null', '-T', '-o', 'BatchMode=yes',
            '-o', 'IdentityAgent=none', '-o', 'IdentitiesOnly=yes', '-i', '/dev/null',
            '-o', 'StrictHostKeyChecking=yes', '-o', 'HostKeyAlgorithms=ssh-ed25519',
            '-o', f'UserKnownHostsFile={known_hosts}', '-o', 'GlobalKnownHostsFile=/dev/null',
            '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
            '-o', 'ServerAliveCountMax=3', '-o', 'ExitOnForwardFailure=yes',
            '-R', f'80:127.0.0.1:{self.origin}', 'nokey@localhost.run',
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def read_output():
            for line in self.process.stdout:
                self.output.append(line.strip())
                match = re.search(r'https://[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:lhr\.life|localhost\.run)\b', line)
                if match and match.group(0) not in ('https://admin.localhost.run', 'https://www.localhost.run'):
                    self.url = match.group(0)
                    self.ready.set()
            self.ready.set()

        threading.Thread(target=read_output, daemon=True).start()
        if not self.ready.wait(timeout) or not self.url or self.process.poll() is not None:
            details='\n'.join(self.output)
            self.stop()
            raise RuntimeError('Could not create the internet invitation relay.\n'+details)
        return self.url

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if self.process.stdout is not None:
                self.process.stdout.close()
        if self.directory is not None:
            self.directory.cleanup()
