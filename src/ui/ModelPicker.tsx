import { useMemo } from 'react';
import { useModels } from '../state/models';
import { SelectField } from './Field';

const pct = (v: number | null) => (v === null ? '' : ` · ${(v * 100).toFixed(1)} %`);

/**
 * Chooses the active model, which Practice, Live, Train and Explain share.
 * By default it is hidden when there is nothing to choose between.
 */
export function ModelPicker({ always = false }: { always?: boolean }) {
  const saved = useModels((s) => s.models);
  const base = useModels((s) => s.base);
  const active = useModels((s) => s.active);
  const activate = useModels((s) => s.activate);
  const options = useMemo(() => {
    const all = base ? [base, ...saved] : saved;
    const list = all.map((m) => ({ value: m.id, label: `${m.name}${pct(m.metrics.valAcc)}` }));
    return active || list.length === 0 ? list : [{ value: '', label: 'Choose a model' }, ...list];
  }, [base, saved, active]);
  if (options.length === 0) return null;
  if (!always && options.length === 1 && active) return null;
  return (
    <SelectField
      label="Model"
      value={active?.id ?? ''}
      options={options}
      onChange={(id) => {
        if (id) void activate(id);
      }}
    />
  );
}
