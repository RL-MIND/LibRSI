"""Restricted HarnessPatch semantics for the BFCL MetaRSI adaptation.

Protocol reference: CosmosMind-ai/RSI-Harness, commit
7bf09774bbe205956ec5a46e5f934602224cc437, src/harness/genome.ts.
This is an independent Python adapter, not the upstream Pi runtime.
"""
import copy
import json

from librsi.operators.gepa_components import PromptComponents


OPERATIONS = ('append_system_prompt', 'add_memory_entries', 'set_memory_entries')
MEMORY_KINDS = ('knowledge', 'positive_pattern', 'anti_pattern')


class PatchCodec:
    codec_class = PromptComponents

    def __init__(self, artifact, rows, max_active_chars=12000, memory_entries=None):
        from common import digest
        self.codec = self.codec_class(artifact, ['instructions_extra', 'memory.entries'], rows)
        self.parent_id = digest(artifact)
        self.max_active_chars = max_active_chars
        self.parent = {
            'append_system_prompt': self.codec.seed['instructions_extra'],
            'memory': [{'kind': 'knowledge', 'content': text} for text in
                       json.loads(self.codec.seed['memory.entries'])],
        }
        if memory_entries is not None:
            typed = {**self.parent, 'memory': copy.deepcopy(memory_entries)}
            self.validate_genome(typed)
            if [e['content'] for e in memory_entries] != [e['content'] for e in self.parent['memory']]:
                raise ValueError('Typed memory provenance disagrees with effective artifact')
            self.parent = typed

    def validate_genome(self, genome):
        if not isinstance(genome, dict) or set(genome) != {'append_system_prompt', 'memory'}:
            raise ValueError('Restricted genome requires prompt and memory only')
        prompt, entries = genome['append_system_prompt'], genome['memory']
        if not isinstance(prompt, str) or len(prompt) > 8000:
            raise ValueError('Supplementary prompt must be a string of at most 8000 characters')
        if not isinstance(entries, list) or len(entries) > 8:
            raise ValueError('Memory must contain at most 8 entries')
        seen = set()
        for entry in entries:
            if (not isinstance(entry, dict) or set(entry) != {'kind', 'content'}
                    or entry['kind'] not in MEMORY_KINDS
                    or not isinstance(entry['content'], str) or not entry['content'].strip()
                    or len(entry['content']) > 500):
                raise ValueError('Memory requires a supported kind and 1..500 character content')
            if entry['content'] in seen:
                raise ValueError('Duplicate memory content')
            seen.add(entry['content'])
        if len(prompt) + sum(len(e['content']) for e in entries) > self.max_active_chars:
            raise ValueError('Active prompt/memory complexity budget exceeded')
        return genome

    def artifact(self, genome):
        self.validate_genome(genome)
        return self.codec.artifact_for({
            'instructions_extra': genome['append_system_prompt'],
            'memory.entries': json.dumps([e['content'] for e in genome['memory']], ensure_ascii=False),
        })

    def apply(self, patch, evidence_refs):
        required = {'parent_genome_id', 'hypothesis', 'operations', 'expected_effect', 'risks', 'evidence_refs'}
        if not isinstance(patch, dict) or set(patch) != required:
            raise ValueError('Patch must contain exactly the six declared fields')
        if patch['parent_genome_id'] != self.parent_id:
            raise ValueError('Patch targets a different parent genome')
        for name in ('hypothesis', 'expected_effect'):
            if not isinstance(patch[name], str) or not patch[name].strip() or len(patch[name]) > 2000:
                raise ValueError(name + ' must contain 1..2000 characters')
        risks = patch['risks']
        if (not isinstance(risks, list) or not 1 <= len(risks) <= 10
                or any(not isinstance(x, str) or not x.strip() or len(x) > 1000 for x in risks)):
            raise ValueError('risks must contain 1..10 nonempty bounded strings')
        refs = patch['evidence_refs']
        if (not isinstance(refs, list) or not refs or any(not isinstance(x, str) for x in refs)
                or len(set(refs)) != len(refs) or not set(refs) <= set(evidence_refs)):
            raise ValueError('evidence_refs must identify provided Improve evidence')
        operations = patch['operations']
        if not isinstance(operations, list) or not 1 <= len(operations) <= 8:
            raise ValueError('Patch requires 1..8 operations')
        genome = copy.deepcopy(self.parent)
        for operation in operations:
            if (not isinstance(operation, dict) or set(operation) != {'op', 'value'}
                    or operation['op'] not in OPERATIONS):
                raise ValueError('Unsupported patch operation or fields')
            op, value = operation['op'], operation['value']
            if op == 'append_system_prompt':
                # Upstream operation REPLACES the supplementary prompt field.
                genome['append_system_prompt'] = copy.deepcopy(value)
            elif op == 'set_memory_entries':
                genome['memory'] = copy.deepcopy(value)
            else:
                if not isinstance(value, list):
                    raise ValueError('add_memory_entries requires a list')
                for entry in value:
                    if entry not in genome['memory']:
                        genome['memory'].append(copy.deepcopy(entry))
            self.validate_genome(genome)
        artifact = self.artifact(genome)
        if artifact == self.codec.artifact:
            raise ValueError('Patch does not change effective BFCL behavior')
        return genome

    def merge(self, left, right):
        """Three-way merge; conflicting replacements never silently overwrite."""
        self.validate_genome(left)
        self.validate_genome(right)
        merged = copy.deepcopy(left)
        field = 'append_system_prompt'
        if left[field] == self.parent[field]:
            merged[field] = right[field]
        elif right[field] not in (self.parent[field], left[field]):
            raise ValueError('Conflicting supplementary prompt replacements')
        old, a, b = self.parent['memory'], left['memory'], right['memory']
        if a == old:
            merged['memory'] = copy.deepcopy(b)
        elif b != old and a != b:
            if not all(e in a and e in b for e in old):
                raise ValueError('Conflicting memory replacement/removal')
            merged['memory'] = copy.deepcopy(a + [e for e in b if e not in a])
        self.artifact(merged)
        return merged

    def displaced(self, genome):
        return [copy.deepcopy(e) for e in self.parent['memory'] if e not in genome['memory']]
