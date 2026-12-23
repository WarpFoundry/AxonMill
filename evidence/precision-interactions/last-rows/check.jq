def require($ok): if $ok then . else error("inconsistent last-row report") end;
. as $data |
require(.panels==[$source[].panel_sha256] and
    all($source[]; .checkpoint_sha256==$data.checkpoint_sha256) and
    [.choices[]|.[:2]]==[$source[].samples[]|[.id,.token]] and
    [.choices[][0]]==[$scores[0][]|.[0]] and
    (.choices|length)==768 and (.first|length)==768 and
    (.boundaries|length)==(.squared_sums|length) and
    .boundaries[-1]=="classifier_input" and
    all(.squared_sums[]; length==2 and (.[1]>0) and
        all(.[]; type=="number" and isfinite and .>=0))) |
def norm($i): (.squared_sums[$i]|(.[0]/.[1])|sqrt);
{first:(.first|group_by(.)|map({stage:$data.boundaries[.[0]],count:length})),
 first_mixer:norm(2),middle:norm(((.boundaries|length)-1)/2),classifier:norm(-1),
 panels:[0,1]|map(. as $p |
   ($p*384) as $offset |
   [range(384) as $i |
      $data.choices[$i+$offset] as [$id,$source_pick,$head] |
      $scores[0][$i+$offset][1] as $native |
      $source[$p].samples[$i].answer as $answer |
      {id:$id,native:$native,projected:$head,source:$source_pick,answer:$answer}] |
   {source_correct:map(select(.source==.answer))|length,
    native_correct:map(select(.native==.answer))|length,
    projected_correct:map(select(.projected==.answer))|length,
    vs_native:[.[]|select(.projected!=.native)|.id],
    vs_source:map(select(.projected!=.source))|length})}
