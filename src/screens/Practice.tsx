import { Columns } from '../ui/Columns';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';

export function PracticeScreen() {
  return (
    <Screen title="Practice">
      <Columns
        left={<Section index={1} label="setup" />}
        main={<Section index={2} label="practice" />}
        right={<Section index={3} label="details" />}
      />
    </Screen>
  );
}
