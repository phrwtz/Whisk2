"""Return a ready local game to the exact browser tab that requested it."""
from __future__ import annotations
import re
import subprocess
import sys
import webbrowser
from urllib.parse import urlsplit

# A launch request can select only these known browser applications.
BROWSERS={
    'chrome':[('com.google.Chrome','chrome'),('com.google.Chrome.beta','chrome'),('com.google.Chrome.canary','chrome')],
    'safari':[('com.apple.Safari','safari'),('com.apple.SafariTechnologyPreview','safari')],
    'edge':[('com.microsoft.edgemac','chrome')],
    'brave':[('com.brave.Browser','chrome')],
    'chromium':[('org.chromium.Chromium','chrome')],
    'vivaldi':[('com.vivaldi.Vivaldi','chrome')],
    'opera':[('com.operasoftware.Opera','chrome')],
}


def handoff_script(bundle,kind):
    if (bundle,kind) not in [entry for entries in BROWSERS.values() for entry in entries]:
        raise ValueError('Unsupported browser')
    select=('set current tab of candidateWindow to candidateTab' if kind=='safari'
            else 'set active tab index of candidateWindow to tabNumber')
    return f'''on run argv
    set targetURL to item 1 of argv
    set launchMarker to "#whisk-launch=" & item 2 of argv
    if application id "{bundle}" is not running then return "not-running"
    using terms from application id "{bundle}"
        tell application id "{bundle}"
            repeat with candidateWindow in windows
                set tabNumber to 0
                repeat with candidateTab in tabs of candidateWindow
                    set tabNumber to tabNumber + 1
                    set candidateURL to ""
                    try
                        set candidateURL to (URL of candidateTab) as text
                    end try
                    if candidateURL ends with launchMarker then
                        set URL of candidateTab to targetURL
                        {select}
                        set index of candidateWindow to 1
                        activate
                        return "navigated"
                    end if
                end repeat
            end repeat
        end tell
    end using terms from
    return "not-found"
end run
'''


def running_applications():
    # Query running bundle identifiers without launching applications or reading
    # browser content. Only the requested, running browser is scripted below.
    script = '''ObjC.import('AppKit');
var applications = $.NSWorkspace.sharedWorkspace.runningApplications;
var identifiers = [];
for (var i = 0; i < applications.count; i++) {
    var identifier = applications.objectAtIndex(i).bundleIdentifier;
    if (identifier) identifiers.push(ObjC.unwrap(identifier));
}
JSON.stringify(identifiers);'''
    import json
    try:
        result=subprocess.run(['/usr/bin/osascript','-l','JavaScript','-e',script],
            capture_output=True,text=True,timeout=10)
        return set(json.loads(result.stdout)) if result.returncode==0 else set()
    except (OSError,ValueError,subprocess.TimeoutExpired):
        return set()


def return_to_browser(url,launch_id,browser='auto'):
    if sys.platform!='darwin':
        return False
    parsed=urlsplit(url)
    if (parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost')
            or parsed.username or parsed.password or not parsed.port
            or not re.fullmatch('[a-f0-9]{32}',launch_id)):
        raise ValueError('Invalid local browser handoff')
    if browser!='auto' and browser not in BROWSERS:
        raise ValueError('Unsupported browser')
    candidates=(BROWSERS[browser] if browser!='auto' else
                [entry for entries in BROWSERS.values() for entry in entries])
    running=running_applications()
    for bundle,kind in candidates:
        if bundle not in running:
            continue
        try:
            result=subprocess.run(['/usr/bin/osascript','-',url,launch_id],
                input=handoff_script(bundle,kind),capture_output=True,text=True,timeout=90)
        except (OSError,subprocess.TimeoutExpired):
            return False
        if result.returncode==0 and result.stdout.strip()=='navigated':
            return True
        # Don't ask for automation permissions for additional browsers when the
        # requested browser explicitly denied access.
        if '-1743' in result.stderr:
            return False
    return False


def show_game(url,launch_id=None,browser='auto'):
    if launch_id:
        if return_to_browser(url,launch_id,browser):
            return True
        print('Could not return to the original browser tab. Allow Terminal to control your browser if macOS asks, or paste the local address above into that tab. No additional tab was opened.',flush=True)
        return False
    webbrowser.open(url)
    return True
