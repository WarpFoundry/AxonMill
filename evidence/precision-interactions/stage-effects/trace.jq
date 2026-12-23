. as $cand |
($conf[0].text_config.layer_types | to_entries |
 map(select(.value=="full_attention") | "layers.\(.key)")) as $stages |
(($stages|length)+1) as $depth |
[$panel[0].rows[]|select((.tokens|length)<256)|.id] | (. + reverse) as $keys |
if ($seq|length)!=($keys|length)*$depth or ($result|length)!=($keys|length)
then error("partial capture") end |
{quality_sha:$cand.quality_sha, checkpoint_sha256:$cand.checkpoint_sha256,
 candidate_sha256:$cand.worker_sha256, probe_sha256:$worker,
 width:16, max_tokens:255, stages:$stages,
 rows:[range(0; $keys|length) as $i |
       $seq[$i*$depth:($i+1)*$depth] as $r |
       if $result[$i].ok.token_ids!=[$r[-1][0][0]] or
          ($result[$i].ok.token_logprobs|length)!=1
       then error("unexpected greedy endpoint") end |
       {id:$keys[$i],score:$result[$i].ok.token_logprobs[0],rankings:$r}]}
