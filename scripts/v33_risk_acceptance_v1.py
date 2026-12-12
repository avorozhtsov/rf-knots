"""Pure validation of explicit human480 acceptance, NOT a technical release.

No filesystem/OS/model calls. Future adapter supplies independently SHA-verified
receipt contents. Never convert a failed retention canary into a passing one.
"""
AUTHORITY_PATH='research/480-current-v33-tradeoff-acceptance.md'
AUTHORITY_SHA='5c3a6ddead38ee0a4976f5a6291b4257a63cc017272e495010d92a15acf0a2e6'
CPU004_SHA='27c7b9bec88708183226046dc11ad8efcbcf92956d578f2bb4b3661059957913'
LONG_SHA='620be25046352d64068b6ae290a7486b0651386743aea76f5c6c85bb5384c511'
FORMULA_PINS={
    'scripts/rollout_preferences_v33.py':'16f84455344b14c2c5645ac76b7f39c5976bf3511b132ad75b78e9dfd4668184',
    'scripts/balanced_rollout_preferences_v33.py':'13a8072d8d6b71693105f1fe9ab515f9c54446e63161adaa4e97dbf9ce85b2ac',
}


def validate(receipt, cpu004, current_verified_pins):
    if (receipt.get('schema')!='v33-human-risk-acceptance-v1'
            or receipt.get('status')!='accepted_current_v33_preference_tradeoff'
            or receipt.get('authority')!=AUTHORITY_PATH
            or receipt.get('authority_sha256')!=AUTHORITY_SHA
            or receipt.get('CPU004_sha256')!=CPU004_SHA
            or receipt.get('long_assessment_sha256')!=LONG_SHA):
        raise ValueError('missing exact human authority or historical evidence')
    if (receipt.get('technical_release_created') is not False
            or receipt.get('native_launch_authorized') is not False):
        raise ValueError('risk receipt is not a native/technical release')
    expected={AUTHORITY_PATH:AUTHORITY_SHA,**FORMULA_PINS}
    if any(current_verified_pins.get(p)!=h for p,h in expected.items()):
        raise ValueError('authority/current formula changed')
    if (cpu004.get('status')!='failed_STAGED_TRAIN_retention_canary_v33'
            or cpu004.get('TRAIN_canary',{}).get('passed') is not False):
        raise ValueError('historical failed canary must not be rewritten')
    if (cpu004.get('AdamW_states')!=71 or cpu004.get('updates')!=8
            or any(cpu004.get(k) is not True for k in
                   ['exact_CPU_restore','teacher_frozen','teacher_RNG_neutral','no_live_writes'])
            or any(cpu004.get(k) is not False for k in
                   ['weights_saved','active_clock_modified','native_verified','cutover','D_origin_initialized'])):
        raise ValueError('risk acceptance does not waive technical CPU failures')
    results=cpu004.get('results',[])
    if len(results)!=8:
        raise ValueError('missing actual engineering update evidence')
    if any(sum(m.get('positive_sampling_source')==s for m in results)!=4
           for s in ['retained','random']):
        raise ValueError('missing balanced source evidence')
    import math
    for metrics in results:
        share=metrics.get('actual_MCTS_norm_share',float('nan'))
        if (not math.isfinite(share) or abs(share-.5)>1e-6
                or metrics.get('real_AdamW_steps_this_update')!=1
                or metrics.get('rollout_ownership_checked') is not True
                or metrics.get('aux_loss')!=0 or metrics.get('rehearsal_encoder_grad_norm')!=0):
            raise ValueError('risk acceptance does not waive budgets/ownership/optimizer failure')
        for key in ['F_loss','positive_loss','F_raw_full_norm','MCTS_raw_full_norm','balance_ema_f']:
            v=metrics.get(key,float('nan'))
            if not math.isfinite(v) or v<0:
                raise ValueError('nonfinite/invalid engineering metric:'+key)
        if min(metrics['F_raw_full_norm'],metrics['MCTS_raw_full_norm'])<=1e-12:
            raise ValueError('vanishing engineering gradient')
    return dict(status='accepted_retention_risk_ONLY',canary_still_failed=True,
                technical_release_created=False,native_launch_authorized=False,
                still_required=['source-safe atomic adapter','immutable supervisor/health',
                                'latest full state and D origin','native commissioning'])
