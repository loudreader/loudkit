import { cover, order } from '../../../lib/voice-cover';

export const getStaticPaths = () => order.map((voice) => ({ params: { voice } }));

export const GET = ({ params }: { params: { voice: string } }) =>
  new Response(cover(params.voice), { headers: { 'Content-Type': 'image/svg+xml' } });
