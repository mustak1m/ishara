// GET: everyone reads published signs. POST: admin only.
// Needs a KV binding named SIGNS and a secret named ADMIN_KEY.
const json = (data, status = 200) => Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
const valid = (e) =>
  typeof e?.word === 'string' && e.word.length > 0 && e.word.length <= 40 &&
  Array.isArray(e.vector) && e.vector.length > 0 && e.vector.length <= 2048 && e.vector.every(Number.isFinite);
const read = async (env) => (await env.SIGNS.get('signs', 'json')) ?? [];

export async function onRequestGet({ env }) {
  return json(await read(env));
}

export async function onRequestPost({ request, env }) {
  if (!env.ADMIN_KEY || request.headers.get('x-admin-key') !== env.ADMIN_KEY) return json({ error: 'Wrong password' }, 401);
  const body = await request.json().catch(() => null);
  let signs = await read(env);
  if (typeof body?.remove === 'string') {
    signs = signs.filter((e) => e.word !== body.remove);
  } else if (Array.isArray(body?.add) && body.add.every(valid)) {
    const words = new Set(body.add.map((e) => e.word));
    signs = [...signs.filter((e) => !words.has(e.word)), ...body.add.map(({ word, vector }) => ({ word, vector }))];
  } else return json({ error: 'Bad data' }, 400);
  if (signs.length > 1000) return json({ error: 'Too many clips (limit 1000)' }, 413);
  await env.SIGNS.put('signs', JSON.stringify(signs));
  return json(signs);
}
