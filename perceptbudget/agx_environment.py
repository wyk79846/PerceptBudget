"""Use the current-device compiled-environment cleanup evidence for AGX."""


def compiled_cleanup_gate(report, tasks, version):
    expected = {tuple(t) for t in tasks or []}
    cases = report.get('cases', [])
    actual = {(c.get('suite'), c.get('task_id')) for c in cases}
    cleanup = report.get('render_cleanup', {})
    if (report.get('status') != 'passed' or report.get('frozen') is not True
            or report.get('version') != version or not expected
            or actual != expected or len(cases) != len(actual)
            or not all(c.get('passed') is True for c in cases)
            or cleanup.get('errors') != []
            or type(cleanup.get('shared_egl')) is not bool
            or not isinstance(cleanup.get('freed'), int) or cleanup['freed'] <= 0):
        raise ValueError('Require current-device passed compiled-environment cleanup evidence')
    return dict(passed=True,
        candidate='hard_reset_shared_egl' if cleanup['shared_egl'] else 'hard_reset_render_buffer_cleanup',
        cases=cases, render_cleanup=cleanup,
        scope='Current AGX MuJoCo binary/render replay for the exact selected tasks; no NX gate reused')
