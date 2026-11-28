import { Columns } from '../ui/Columns';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';

export function TrainScreen() {
  return (
    <Screen title="Train">
      <Columns
        left={<Section index={1} label="setup" />}
        main={<Section index={2} label="train" />}
        right={<Section index={3} label="details" />}
      />
    </Screen>
  );
}
