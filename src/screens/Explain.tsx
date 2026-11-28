import { Columns } from '../ui/Columns';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';

export function ExplainScreen() {
  return (
    <Screen title="Explain">
      <Columns
        left={<Section index={1} label="setup" />}
        main={<Section index={2} label="explain" />}
        right={<Section index={3} label="details" />}
      />
    </Screen>
  );
}
