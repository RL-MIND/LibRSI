from librsi.api import Selector


class DeciCoSelector(Selector):
    """Calls the original selector with identical arguments and random seed."""
    def select(self, context, available):
        from controller import selector
        x = context._legacy
        return selector.select(context.diagnosis, x['policy'], available, context.seed,
            context.workdir / 'controller.json', client_model=context.state['model'],
            scheduler_policy=x['scheduler'], history=context.history,
            max_gap=context.config.get('operator_max_gap', 6),
            balance=context.config.get('operator_balance'), experience=x['experience'],
            config=context.config, run_root=x['run_root'],
            decision_id=f'outer-{context.iteration:06d}')

