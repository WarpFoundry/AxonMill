# Compare only common greedy choices when measuring score error.
def avg: if length>0 then add/length else null end;
if length!=4 then error("missing capture") end |
.[0].rows as $panel | .[1:] as $runs |
if any($runs[]; .quality_sha!=$runs[0].quality_sha or (.rows|map(.id))!=($panel|map(.id)))
   or $runs[0].checkpoint_sha256!=$runs[1].checkpoint_sha256
then error("unmatched inputs") end |
[$panel,$runs[0].rows,$runs[1].rows,$runs[2].rows] | transpose |
map(. as [$q,$a,$b,$peer] |
    if $a.token!=$a.reverse or $a.score!=$a.reverse_score then error("unstable control") end |
    {long:(($q.tokens|length)>=256), changed:($a.token!=$b.token),
     score_changed:($a.score!=$b.score),
     common:($a.token==$b.token and $a.token==$peer.token and
             ($peer.reverse_score==null or $peer.reverse_score==$peer.score)),
     before:(($a.score-$peer.score)|fabs), after:(($b.score-$peer.score)|fabs)}) |
group_by(.long) | map(map(select(.common)) as $common |
    {long:.[0].long, questions:length, choices:map(select(.changed))|length,
     scores:map(select(.score_changed))|length, common:($common|length),
     unified_mae:($common|map(.before)|avg), batched_mae:($common|map(.after)|avg)})
