import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from .config import TrainConfig
from .data import prepared_split, read_jsonl
from .backend import MockBackend, TransformersBackend, MLXBackend
from .experiment import run
from .evaluate import summarize


def add_native_runtime_arguments(parser):
    parser.add_argument('--rollout-max-seqs',type=int,default=32)
    parser.add_argument('--rollout-actors',type=int,default=1,help='Frozen-policy native replicas within the allocation')
    parser.add_argument('--rollout-tp',type=int,default=1,help='Tensor parallel GPUs per native replica')
    parser.add_argument('--rollout-prefill-tokens',type=int,default=8192)


def build_parser():
    parser = argparse.ArgumentParser(description='Matched multilingual math experiments')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare-local', help='Prepare your own training and held-out JSONL files')
    p.add_argument('--train', required=True)
    p.add_argument('--test', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--train-n', type=int, required=True)
    p.add_argument('--val-n', type=int, required=True)
    p.add_argument('--seed', type=int, default=230)
    p = sub.add_parser('bind-data', help='Bind a model profile to a verified prepared training dataset')
    p.add_argument('--config', required=True, dest='config_path')
    p.add_argument('--data-dir', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('prepare', help='Prepare training data from pinned public sources')
    p.add_argument('--sources', default='configs/training-sources.json')
    p.add_argument('--out', default='data/prepared')
    p.add_argument('--cache', default='.cache/training-sources')
    p.add_argument('--tokenizer', required=True, help='Official pinned data-only tokenizer.json')
    p.add_argument('--tokenizer-sha256', required=True)
    p.add_argument('--benchmark-sources', default='configs/benchmark-sources.json')
    p.add_argument('--additional-heldout', help='Optional extra JSONL to protect from training overlap')
    p.add_argument('--val-n', type=int, default=1024)
    p.add_argument('--max-question-tokens', type=int, default=1024)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--seed', type=int, default=230)
    p = sub.add_parser('prepare-benchmarks', help='Prepare pinned held-out data without inference')
    p.add_argument('--sources', default='configs/benchmark-sources.json')
    p.add_argument('--out', default='data/benchmarks')
    p.add_argument('--train-reference', default='data/prepared/train.jsonl')
    p.add_argument('--val-reference', default='data/prepared/val.jsonl')
    p.add_argument('--offline', action='store_true', help='Use already cached pinned Parquet files only')
    for command in ('train', 'run'):
        p = sub.add_parser(command)
        p.add_argument('--config', required=True, dest='config_path')
        p.add_argument('--data', dest='data_path')
        p.add_argument('--out')
        p.add_argument('--device', default='auto', choices=['auto', 'mps', 'cpu', 'cuda'])
        p.add_argument('--plan', action='store_true', help='Validate without model loading or output writes')
        add_native_runtime_arguments(p)
        if command == 'train':
            p.add_argument('--resume', action='store_true')
            p.add_argument('--rollout-aggregation-wave-policy',choices=['conservative','shared_prefix_estimate'])
            p.add_argument('--rollout-aggregation-wave-tokens',type=int)
            p.add_argument('--learner-cpu-residency',action='store_true',help='Opt-in same-GPU learner/optimizer CPU residency during frozen rollouts')
            p.add_argument('--rollout-memory-fraction',type=float,default=.6)
            p.add_argument('--experimental-rollout-batch-invariant',dest='rollout_batch_invariant',
                           choices=['true','false'],default='true',
                           help='Training only: false selects experimental full-precision non-invariant kernels; strict resume pins this choice')
            p.add_argument('--pause-after-updates', type=int, help='Operational checkpoint boundary; scientific target stays fixed')
            p.add_argument('--generation-batch-size',type=int,default=1,
                           help='Parallel identical-prompt samples; recorded and fixed across resume/arms')
            p.add_argument('--rollout-backend',choices=['auto','vllm','transformers'],default='auto',
                           help='Auto uses native vLLM cohorts on allocated CUDA; reference backend on CPU/MPS')
            p.add_argument('--rollout-python',help='Isolated vLLM interpreter; never upgrade the learner environment')
            p.add_argument('--rollout-cohort-size',type=int,default=8)
        else:
            p.add_argument('--adapter')
            p.add_argument('--backend', choices=['mock', 'transformers', 'mlx', 'vllm'], default='transformers')
            p.add_argument('--protocol', choices=['direct', 'aggregate', 'population', 'rsa'], default='aggregate')
            p.add_argument('--rsa-steps', type=int, default=2, help='Includes the initial independent population')
            p.add_argument('--independent-samples', type=int,
                           help='Independent search draws; RSA uses the fixed first population only')
            p.add_argument('--limit', type=int)
            p.add_argument('--allow-test', action='store_true')
            p.add_argument('--benchmark-manifest-sha256', help='Explicit separate held-out suite manifest pin')
            p.add_argument('--inference-dtype', choices=['float16', 'float32', 'bfloat16'],
                           help='Explicit hardware precision override; recorded in run provenance')
            p.add_argument('--progress', action='store_true', help='Journal progress and partial token IDs every 30 seconds')
            p.add_argument('--evaluation-cohort-size',type=int,
                           help='Independent questions per native group; default 8 native, 1 reference')
    p = sub.add_parser('summarize'); p.add_argument('results')
    return parser


def inference_plan(config, data_path, protocol, limit=None, allow_test=False, benchmark_manifest_sha256=None, rsa_steps=2,
                   independent_samples=None):
    if protocol not in ('direct','aggregate','population','rsa'):
        raise ValueError('Unknown evaluation protocol')
    if protocol=='rsa' and (type(rsa_steps) is not int or rsa_steps < 2):
        raise ValueError('RSA requires at least two steps, including initial search')
    if limit is not None and limit < 1:
        raise ValueError('Evaluation limit must be positive')
    benchmark_meta = None
    if benchmark_manifest_sha256:
        if not allow_test:
            raise ValueError('Held-out benchmarks require explicit --allow-test, including dry plans')
        from .benchmarks import prepared_benchmark
        rows, benchmark_meta = prepared_benchmark(data_path, benchmark_manifest_sha256)
        if benchmark_meta['reference_manifest_sha256'] != config.data_manifest_sha256:
            raise ValueError('Benchmark overlap audit uses a different training/validation manifest')
    else:
        rows = prepared_split(config, data_path, {'val', 'test'} if allow_test else {'val'})
    n = min(len(rows), limit) if limit is not None else len(rows)
    k = 1 if protocol == 'direct' else config.n_search
    draws = k if independent_samples is None else independent_samples
    if type(draws) is not int or draws < k or draws % k or (draws != k and protocol not in ('population','rsa')):
        raise ValueError('Independent samples must be a multiple of population size and require population/RSA')
    aggregation_count = 1 if protocol=='aggregate' else k*(rsa_steps-1) if protocol=='rsa' else 0
    cap = draws * config.search_tokens + aggregation_count * config.aggregate_tokens
    plan = dict(split=rows[0]['split'], n=n, protocol=protocol, search_count=draws,
                rsa_population_size=k if protocol=='rsa' else None,
                rsa_output_token_ceiling_per_question=k*config.search_tokens+aggregation_count*config.aggregate_tokens if protocol=='rsa' else None,
                search_token_cap=config.search_tokens,
                aggregation_count=aggregation_count,
                aggregation_token_cap=config.aggregate_tokens if aggregation_count else 0,
                output_token_ceiling_per_question=cap, output_token_ceiling_total=n * cap,
                seed=config.seed, condition='direct' if protocol=='direct' else config.condition,
                rsa_steps=rsa_steps if protocol=='rsa' else None,
                rsa_subset_size=config.subset_size if protocol=='rsa' else None, executed=False)
    if benchmark_meta:
        plan.update(benchmark=rows[0]['benchmark'], benchmark_manifest_sha256=benchmark_manifest_sha256,
                    benchmark_source=benchmark_meta['source'],
                    training_data_manifest_sha256=benchmark_meta['reference_manifest_sha256'])
    return plan


def main():
    parser = build_parser()
    args = vars(parser.parse_args())
    from contextlib import nullcontext
    from .execution import execution_context_declared, require_execution_context
    monitor=nullcontext()
    if (execution_context_declared() and not (args.get('plan') or args.get('dry_run')) and args.get('out') and
            args['command'] in ('train', 'run')):
        from .resources import ResourceMonitor
        out=Path(args['out'])
        execution=require_execution_context()
        path=out.with_name(out.name+'-resources-'+execution.run_id+'.jsonl')
        monitor=ResourceMonitor(path)
    with monitor:
        return execute(parser,args)


def execute(parser,args):
    command = args.pop('command')
    if command == 'prepare-local':
        from .data import prepare
        test_rows = read_jsonl(args['test'])
        if args['train_n'] < 1 or args['val_n'] < 1 or not test_rows:
            parser.error('Train, validation, and test splits must be nonempty')
        result = prepare(read_jsonl(args['train']), test_rows, args['out'],
                         args['train_n'], args['val_n'], args['seed'])
    elif command == 'bind-data':
        config = TrainConfig.load(args['config_path'])
        data = Path(args['data_dir'])
        manifest = hashlib.sha256((data / 'manifest.json').read_bytes()).hexdigest()
        if config.data_manifest_sha256 not in (None, manifest):
            parser.error('Profile is already bound to a different manifest; use an unbound profile')
        config = replace(config, data_manifest_sha256=manifest)
        config.validate()
        for split in ('train', 'val'):
            prepared_split(config, data / f'{split}.jsonl', {split})
        out = Path(args['out'])
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x') as stream:
            json.dump(config.to_dict(), stream, indent=2)
            stream.write('\n')
        result = {'config': str(out), 'data_manifest_sha256': manifest}
    elif command == 'prepare':
        from .training_data import load_catalog, download_source, pinned_token_length, prepare_records, write_prepared
        from .benchmarks import download_benchmark, load_catalog as load_benchmark_catalog
        destination = Path(args['out'])
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            parser.error('Training output is not empty; use a new directory')
        heldout = {
            source.name: [dict(row, split='test') for row in download_benchmark(source, offline=args['offline'])]
            for source in load_benchmark_catalog(args['benchmark_sources'])
        }
        if args['additional_heldout']:
            heldout['additional'] = [dict(row, split='test') for row in read_jsonl(args['additional_heldout'])]
        sources=load_catalog(args['sources'])
        raw={source.name:download_source(source,args['cache'],args['offline']) for source in sources}
        length=pinned_token_length(args['tokenizer'],args['tokenizer_sha256'])
        prepared=prepare_records(sources,raw,heldout,length,validation_n=args['val_n'],
                                 seed=args['seed'],max_question_tokens=args['max_question_tokens'])
        result=write_prepared(destination,prepared,sources,
            hashlib.sha256(Path(args['sources']).read_bytes()).hexdigest(),
            dict(file_sha256=args['tokenizer_sha256'], benchmark_sources_sha256=
                 hashlib.sha256(Path(args['benchmark_sources']).read_bytes()).hexdigest()))
    elif command == 'prepare-benchmarks':
        from .benchmarks import load_catalog, download_benchmark, prepare_suite
        if Path(args['out']).exists() and (not Path(args['out']).is_dir() or any(Path(args['out']).iterdir())):
            parser.error('Benchmark output is not empty; preserve the frozen suite')
        train_path, val_path = Path(args['train_reference']), Path(args['val_reference'])
        if train_path.resolve().parent != val_path.resolve().parent:
            parser.error('Train/val references must come from the same prepared dataset manifest')
        reference_manifest = train_path.parent / 'manifest.json'
        reference_metadata = json.loads(reference_manifest.read_text())
        references = {'train': read_jsonl(train_path), 'val': read_jsonl(val_path)}
        from .data import digest
        if any(digest(rows) != reference_metadata.get('split_hashes', {}).get(split)
               for split, rows in references.items()):
            parser.error('Train/val reference rows differ from their prepared manifest')
        sources = load_catalog(args['sources'])
        datasets = {s.name: download_benchmark(s, offline=args['offline']) for s in sources}
        result = prepare_suite(sources, datasets, references, args['out'],
                    hashlib.sha256(Path(args['sources']).read_bytes()).hexdigest(),
                    hashlib.sha256(reference_manifest.read_bytes()).hexdigest())
    elif command == 'summarize':
        result = summarize(read_jsonl(args['results']))
    else:
        config = TrainConfig.load(args['config_path'])
        plan = args.pop('plan')
        preview = command == 'train' and plan and not args['data_path']
        try:
            config.validate(allow_unbound_data=preview)
        except ValueError as e:
            parser.error(str(e))
        if min(args['rollout_max_seqs'],args['rollout_actors'],args['rollout_tp'],args['rollout_prefill_tokens'])<1:
            parser.error('Native runtime capacities must be positive')
        if command == 'train':
            from .train import run as train, training_plan, rollout_sampling_policy
            args['rollout_batch_invariant']=args['rollout_batch_invariant']=='true'
            if not args['rollout_batch_invariant'] and (args['rollout_backend']=='transformers' or
                    args['device'] in ('cpu','mps')):
                parser.error('Experimental non-invariant kernels require native CUDA rollouts')
            if not 0<args['rollout_memory_fraction']<1:
                parser.error('Actor memory fraction must lie strictly between zero and one')
            if args['learner_cpu_residency'] and (args['rollout_actors']!=1 or args['rollout_tp']!=1):
                parser.error('Learner CPU residency supports one same-GPU actor with TP1')
            if args['rollout_aggregation_wave_tokens'] is not None and (
                    args['rollout_aggregation_wave_policy'] is None or args['rollout_aggregation_wave_tokens']<1):
                parser.error('Positive aggregation-wave tokens require an explicit wave policy')
            if args['generation_batch_size']<1:
                parser.error('Generation batch size must be positive')
            if min(args['rollout_cohort_size'],args['rollout_max_seqs'],args['rollout_actors'],
                   args['rollout_tp'],args['rollout_prefill_tokens'])<1:
                parser.error('Rollout cohort and sequence capacities must be positive')
            if plan:
                rows = prepared_split(config, args['data_path'], {'train'}) if args['data_path'] else None
                result = {'config': config.to_dict(), 'executed': False,
                          'generation_batch_size':args['generation_batch_size'],
                          'rollout_backend':args['rollout_backend'],
                          'rollout_cohort_size':args['rollout_cohort_size'],
                          'rollout_max_seqs':args['rollout_max_seqs'],
                          'rollout_actors':args['rollout_actors'],'rollout_tp':args['rollout_tp'],
                          'rollout_prefill_tokens':args['rollout_prefill_tokens'],
                          'rollout_aggregation_wave_policy':args['rollout_aggregation_wave_policy'],
                          'rollout_aggregation_wave_tokens':args['rollout_aggregation_wave_tokens'],
                          'learner_cpu_residency':args['learner_cpu_residency'],
                          'rollout_memory_fraction':args['rollout_memory_fraction'],
                          'rollout_sampling_policy':rollout_sampling_policy(args['rollout_batch_invariant']),
                          'output_token_ceiling_per_attempt': config.token_ceiling_per_attempt}
                if rows is not None:
                    result['training_plan'] = training_plan(config, rows)
            else:
                if not args['data_path'] or not args['out']:
                    parser.error('Training requires --data and --out')
                result = train(**args)
        else:
            if not args['data_path']:
                parser.error('Evaluation requires --data')
            if args['evaluation_cohort_size'] is not None and args['evaluation_cohort_size']<1:
                parser.error('Evaluation cohort size must be positive')
            try:
                result = inference_plan(config, args['data_path'], args['protocol'], args['limit'],
                                        args['allow_test'], args['benchmark_manifest_sha256'], args['rsa_steps'],
                                        args['independent_samples'])
            except ValueError as e:
                parser.error(str(e))
            if not plan:
                if not args['out']:
                    parser.error('Evaluation requires --out')
                backend_class = {'transformers': TransformersBackend, 'mlx': MLXBackend}
                if args['backend']=='vllm':
                    from .native_backend import NativeBackend
                    backend_class['vllm']=NativeBackend
                extra=dict(config_path=args['config_path'],out=args['out'],max_seqs=args['rollout_max_seqs'],
                    replicas=args['rollout_actors'],tensor_parallel_size=args['rollout_tp'],
                    prefill_tokens=args['rollout_prefill_tokens']) if args['backend']=='vllm' else {}
                backend = MockBackend() if args['backend'] == 'mock' else backend_class[args['backend']](
                        config, device=args['device'], adapter=args['adapter'],
                        inference_dtype=args['inference_dtype'],
                        progress_path=Path(args['out']) / 'progress.jsonl' if args['progress'] else None,**extra)
                if args['benchmark_manifest_sha256']:
                    backend.provenance = dict(backend.provenance,
                            benchmark_manifest_sha256=args['benchmark_manifest_sha256'],
                            benchmark=result['benchmark'], benchmark_source=result['benchmark_source'])
                try:
                    result = run(args['data_path'], args['out'], backend,
                            condition='direct' if args['protocol'] == 'direct' else config.condition,
                            k=config.n_search, search_tokens=config.search_tokens,
                            aggregate_tokens=config.aggregate_tokens, seed=config.seed,
                            limit=args['limit'], verifier=config.verifier, allow_test=args['allow_test'],
                            protocol=args['protocol'],rsa_steps=args['rsa_steps'],subset_size=config.subset_size,
                            cohort_size=args['evaluation_cohort_size'],independent_samples=args['independent_samples'])
                finally:
                    if hasattr(backend,'close'):backend.close()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
