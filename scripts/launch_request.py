#!/usr/bin/env python3
"""Validate a whisk:// request and print a safely quoted local launch command."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import shlex
from urllib.parse import parse_qs,urlsplit

ROOT=Path(__file__).resolve().parents[1]
ACTIONS={'remote':('remote','search'),'local':('local','search'),
         'computer':('human_vs_bot','search'),'computer-legacy':('human_vs_bot','legacy'),
         'demo':('demo','search')}
BROWSERS={'chrome','safari','edge','brave','chromium','vivaldi','opera','auto'}


def launch_arguments(url):
    parsed=urlsplit(url)
    if (parsed.scheme!='whisk' or parsed.netloc not in ACTIONS or parsed.path not in ('','/')
            or parsed.fragment):
        raise ValueError('Unrecognized Whisk launch link')
    query=parse_qs(parsed.query,keep_blank_values=True,strict_parsing=True) if parsed.query else {}
    if set(query)-{'launch','browser'} or any(len(v)!=1 for v in query.values()):
        raise ValueError('Unrecognized Whisk launch parameters')
    mode,engine=ACTIONS[parsed.netloc]
    args=[str(ROOT/'Start Whisk.command'),'--mode',mode,'--bot-engine',engine]
    if mode=='remote':
        args.append('--public')
    if 'launch' in query:
        token=query['launch'][0]
        browser=query.get('browser',['auto'])[0]
        if not re.fullmatch('[a-f0-9]{32}',token) or browser not in BROWSERS:
            raise ValueError('Invalid browser handoff request')
        args+=['--return-tab',token,'--return-browser',browser]
    elif 'browser' in query:
        raise ValueError('Browser handoff needs a launch identifier')
    return args


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    args=parser.parse_args()
    try:
        print(shlex.join(launch_arguments(args.url)))
    except ValueError as error:
        parser.exit(2,str(error)+'\n')
