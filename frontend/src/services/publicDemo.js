export function isPublicDemoReadOnly(backendReadOnly, buildReadOnly) {
  return backendReadOnly === true || String(buildReadOnly).toLowerCase() === "true";
}
