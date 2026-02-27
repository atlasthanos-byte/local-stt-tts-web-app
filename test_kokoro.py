import traceback
import sys

try:
    from kokoro import KPipeline
    import torch
    print('Creating pipeline...', file=sys.stderr)
    pipeline = KPipeline(lang_code='a')
    print('Testing generation...', file=sys.stderr)
    with torch.no_grad():
        for _, _, audio in pipeline('Hello world', voice='af_heart', speed=1.0):
            print(f'Generated audio shape: {audio.shape}', file=sys.stderr)
    print('Success!', file=sys.stderr)
except Exception as e:
    traceback.print_exc()
    sys.exit(1)
