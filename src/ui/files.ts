/** Saves text as a file on the user's device. Nothing is uploaded anywhere. */
export function downloadText(filename: string, text: string, type = 'application/json'): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function timestampForFile(date = new Date()): string {
  return date.toISOString().slice(0, 16).replace(/[:T]/g, '-');
}
