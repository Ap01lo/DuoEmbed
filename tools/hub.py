"""Verify the published binary artifacts, download one, or explicitly upload both."""
import argparse
import hashlib
from pathlib import Path

REPO = 'XulongZhao/DuoEmbed'
META = Path(__file__).resolve().parents[1] / 'hub'


def verify(path, expected):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'Expected a regular file: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected file digest: {path}')
    print('Verified', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'download', 'upload'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['1', '2'], default='2', help='For download only')
    parser.add_argument('--confirm-upload', action='store_true')
    args = parser.parse_args()
    names = ['duoembed-stage1-3dspeaker.safetensors', 'duoembed-stage2-alimeeting.safetensors']
    sums = {name: digest for digest, name in (line.split() for line in (META / 'SHA256SUMS').read_text().splitlines())}
    if args.action == 'download':
        from huggingface_hub import hf_hub_download
        name = names[int(args.stage)-1]
        dest = args.root / name
        if not dest.exists():
            hf_hub_download(repo_id=REPO, filename=name, local_dir=str(args.root))
        verify(dest, sums[name])
        return
    for name in names:
        verify(args.root / name, sums[name])
    if args.action == 'upload':
        if not args.confirm_upload:
            parser.error('Review licenses, model card and destination; then pass --confirm-upload')
        from huggingface_hub import HfApi, CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p/n))
               for p, files in [(args.root, names), (META, ['README.md', 'SHA256SUMS']), (META.parent, ['LICENSE'])] for n in files]
        print(HfApi().create_commit(repo_id=REPO, operations=ops,
                                     commit_message='Release DuoEmbed Stage 1 and 2 inference weights'))


if __name__ == '__main__':
    main()
