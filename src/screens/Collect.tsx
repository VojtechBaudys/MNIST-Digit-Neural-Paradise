import { Columns } from '../ui/Columns';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';

export function CollectScreen() {
  return (
    <Screen title="Collect">
      <Columns
        left={<Section index={1} label="setup" />}
        main={<Section index={2} label="collect" />}
        right={<Section index={3} label="details" />}
      />
    </Screen>
  );
}
