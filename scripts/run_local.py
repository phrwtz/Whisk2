#!/usr/bin/env python3
"""Run Whisk on this computer; --lan enables invitations on the local network."""
from __future__ import annotations
import argparse
import asyncio
import errno
import ipaddress
import os
from pathlib import Path
import socket
import shutil
import sys
import threading
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def lan_address():
    # The UDP connect selects a route but sends no packet or game data.
    try:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.connect(('192.0.2.1',9))
            address=probe.getsockname()[0]
            if not ipaddress.ip_address(address).is_loopback:
                return address
    except OSError:
        pass
    for entry in socket.getaddrinfo(socket.gethostname(),None,socket.AF_INET):
        address=entry[4][0]
        if not ipaddress.ip_address(address).is_loopback:
            return address
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--return-tab',help='Launch identifier of the browser tab to reuse')
    parser.add_argument('--return-browser',choices=('auto','chrome','safari','edge','brave','chromium','vivaldi','opera'),default='auto')
    parser.add_argument('--setup',action='store_true',help='Start the server and show game choices; create an internet link only when Remote is selected')
    parser.add_argument('--public',action='store_true',help='Create an automatic HTTPS invitation for internet play')
    parser.add_argument('--lan',action='store_true',help='Allow a second computer to connect on the local network')
    parser.add_argument('--advertise-host',help='Reachable LAN IP or DNS name to use in the invitation')
    parser.add_argument('--mode',choices=('local','remote','human_vs_bot','demo'))
    args=parser.parse_args()
    if args.return_tab:
        import re
        if not re.fullmatch('[a-f0-9]{32}',args.return_tab):
            parser.error('invalid return-tab identifier')
    if not 0 <= args.port <= 65535:
        parser.error('port must be between 0 and 65535')
    if args.mode == 'remote' and not args.lan:
        args.public=True
    if args.public and args.lan:
        parser.error('choose --public or --lan, not both')
    if args.advertise_host and any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for c in args.advertise_host):
        parser.error('advertise-host must be a hostname or IPv4 address')
    try:
        import uvicorn
        import fastapi
    except ImportError:
        parser.exit(1,'Dependencies are missing. Run Start Whisk.command first.\n')
    os.chdir(ROOT)
    tunnel_binary=None
    if args.public:
        tunnel_binary=shutil.which('ssh')
        if not tunnel_binary:
            parser.exit(1,'OpenSSH is needed for internet play. Install OpenSSH, then start Remote again.\n')
    bind_host='0.0.0.0' if args.lan else '127.0.0.1'
    address=(args.advertise_host or lan_address()) if args.lan else None
    if args.lan and not address:
        parser.exit(1,'No local-network address was found. Connect to Wi-Fi or use --advertise-host with your LAN address.\n')
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try:
            listener.bind((bind_host,args.port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or args.port == 0:
                raise
            listener.bind((bind_host,0))
            print(f'Port {args.port} is already in use; starting a fresh local server.',flush=True)
        port=listener.getsockname()[1]
        from backend.app.hosting import hosting
        parameters={}
        if args.mode:
            parameters['mode']=args.mode
        if args.setup or args.lan or args.public:
            hosting.configure(f'http://{address}:{port}' if args.lan else '')
            parameters['host']=hosting.host_key
        url=f'http://127.0.0.1:{port}/'
        if parameters:
            url+='?'+urlencode(parameters)
        print(f'Whisk local address: {url}',flush=True)
        print('Keep this window open while playing. Press Control-C to stop.\n',flush=True)

        tunnel=None

        def start_public():
            nonlocal tunnel
            from backend.app.tunnel import SshTunnel
            binary = tunnel_binary or shutil.which('ssh')
            if not binary:
                raise RuntimeError('OpenSSH is needed for internet play.')
            print('Creating the public HTTPS invitation link…',flush=True)
            candidate = SshTunnel(binary,port)
            try:
                address = candidate.start()
            except Exception:
                candidate.stop()
                raise
            tunnel = candidate
            print('Internet invitation ready. O’s host window will show the link.',flush=True)
            return address

        if args.setup:
            hosting.public_starter = start_public

        class LocalServer(uvicorn.Server):
            async def startup(self,sockets=None):
                nonlocal tunnel
                await super().startup(sockets=sockets)
                if self.started and args.public:
                    hosting.public_starter = start_public
                    try:
                        await asyncio.to_thread(hosting.ensure_address)
                    except Exception:
                        self.should_exit=True
                        raise
                if self.started and not args.no_browser:
                    from scripts.browser_handoff import show_game
                    threading.Thread(target=show_game,args=(url,args.return_tab,args.return_browser),daemon=True).start()

        try:
            LocalServer(uvicorn.Config('backend.app.main:app',host=bind_host,port=port)).run(sockets=[listener])
        finally:
            if tunnel is not None:
                tunnel.stop()


if __name__ == '__main__':
    main()
