// What the server says exists.

const ENDPOINT = "/fun/api/modules";

export async function fetchManifest() {
  const response = await fetch(ENDPOINT);
  if (!response.ok) throw new Error(`${ENDPOINT} answered ${response.status}`);
  return response.json();
}
