import { describe, expect, it } from 'vitest';
import { CameraUnsupportedError, classifyCameraError } from './camera';

const domError = (name: string) => Object.assign(new Error(name), { name });

describe('classifyCameraError', () => {
  it('maps permission errors to denied', () => {
    expect(classifyCameraError(domError('NotAllowedError'))).toBe('denied');
    expect(classifyCameraError(domError('SecurityError'))).toBe('denied');
    expect(classifyCameraError(domError('PermissionDeniedError'))).toBe('denied');
  });

  it('maps missing devices to no-camera', () => {
    expect(classifyCameraError(domError('NotFoundError'))).toBe('no-camera');
    expect(classifyCameraError(domError('DevicesNotFoundError'))).toBe('no-camera');
    expect(classifyCameraError(domError('OverconstrainedError'))).toBe('no-camera');
  });

  it('maps everything else to error', () => {
    expect(classifyCameraError(domError('NotReadableError'))).toBe('error');
    expect(classifyCameraError(new CameraUnsupportedError('x'))).toBe('error');
    expect(classifyCameraError('nope')).toBe('error');
    expect(classifyCameraError(null)).toBe('error');
    expect(classifyCameraError({ name: 42 })).toBe('error');
  });
});
