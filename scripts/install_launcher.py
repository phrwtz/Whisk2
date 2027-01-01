#!/usr/bin/env python3
"""Register the macOS whisk:// link handler for this downloaded checkout."""
from __future__ import annotations
import argparse
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REGISTER = '/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister'


def applescript_string(value):
    return '"' + str(value).replace('\\','\\\\').replace('"','\\"') + '"'


def install(destination=None, register=True):
    if sys.platform != 'darwin':
        print('Browser launch links are available on macOS. Start scripts/run_local.py directly on other systems.')
        return
    destination = Path(destination) if destination else Path.home()/'Applications'/'Whisk Launcher.app'
    info = destination/'Contents/Info.plist'
    if info.exists():
        metadata = plistlib.loads(info.read_bytes())
        if metadata.get('WhiskProjectPath') == str(ROOT) and metadata.get('WhiskLauncherRevision') == 2:
            verification = subprocess.run(['/usr/bin/codesign', '--verify', '--deep', '--strict', str(destination)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if verification.returncode:
                subprocess.run(['/usr/bin/codesign', '--force', '--deep', '--sign', '-', str(destination)], check=True)
            if register:
                subprocess.run([REGISTER, '-f', str(destination)], check=True)
            return
        if metadata.get('CFBundleIdentifier') != 'org.whisk.local-launcher':
            raise RuntimeError(f'{destination} is not a managed Whisk launcher. Choose a different --output.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    launcher = applescript_string(ROOT/'Start Whisk.command')
    source = '''on open location targetURL
    set selectedEngine to "search"
    if targetURL is "whisk://remote" or targetURL is "whisk://remote/" then
        set selectedMode to "remote"
    else if targetURL is "whisk://local" or targetURL is "whisk://local/" then
        set selectedMode to "local"
    else if targetURL is "whisk://computer" or targetURL is "whisk://computer/" then
        set selectedMode to "human_vs_bot"
    else if targetURL is "whisk://computer-legacy" or targetURL is "whisk://computer-legacy/" then
        set selectedMode to "human_vs_bot"
        set selectedEngine to "legacy"
    else if targetURL is "whisk://demo" or targetURL is "whisk://demo/" then
        set selectedMode to "demo"
    else
        return
    end if
    set launchCommand to quoted form of LAUNCHER_PATH & " --mode " & selectedMode & " --bot-engine " & selectedEngine
    if selectedMode is "remote" then set launchCommand to launchCommand & " --public"
    tell application "Terminal"
        activate
        do script launchCommand
    end tell
end open location
on run
    set launchCommand to quoted form of LAUNCHER_PATH
    tell application "Terminal"
        activate
        do script launchCommand
    end tell
end run
'''.replace('LAUNCHER_PATH', launcher)
    with tempfile.TemporaryDirectory(prefix='whisk-link-') as directory:
        script = Path(directory)/'launcher.applescript'
        script.write_text(source)
        subprocess.run(['/usr/bin/osacompile','-o',str(destination),str(script)],check=True)
    metadata = plistlib.loads(info.read_bytes())
    metadata.update(CFBundleIdentifier='org.whisk.local-launcher', CFBundleName='Whisk Launcher',
                    WhiskProjectPath=str(ROOT), WhiskLauncherRevision=2,
                    CFBundleURLTypes=[{'CFBundleURLName':'Whisk local game','CFBundleURLSchemes':['whisk']}])
    info.write_bytes(plistlib.dumps(metadata))
    # Changing URL registration invalidates the compiler's ad-hoc signature.
    subprocess.run(['/usr/bin/codesign', '--force', '--deep', '--sign', '-', str(destination)], check=True)
    if register:
        subprocess.run([REGISTER,'-f',str(destination)],check=True)
    print(f'Installed browser launch links: {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-register',action='store_true')
    args = parser.parse_args()
    install(args.output,not args.no_register)
