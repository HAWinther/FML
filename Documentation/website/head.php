<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<!-- Activating Header -->
<link rel='stylesheet' id='bootstrap-css' href='style/bootstrap.min.css?ver=3.3.6' type='text/css' media='all' />
<link rel='stylesheet' id='gcsn-style-css' href='style/theme.css?v=2026-12-08' type='text/css' media='all' />

<link rel="canonical" href="#" />
<link rel='shortlink' href='#' />

<!-- Load MathJax -->
<script type="text/x-mathjax-config">
  MathJax.Hub.Config({
    tex2jax: {inlineMath: [['$','$'], ['\\(','\\)']]},
    // Break equations that are wider than the screen (phones) over several lines instead of overflowing
    CommonHTML: {linebreaks: {automatic: true}},
    "HTML-CSS": {linebreaks: {automatic: true}},
    SVG: {linebreaks: {automatic: true}}
  });
</script>
<script type="text/javascript" src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.1/MathJax.js?config=TeX-MML-AM_CHTML"></script>

<?php
// Block one crawler that hammered the site
if (($_SERVER['REMOTE_ADDR'] ?? '') == "13.66.139.158") die();
?>

<!-- Visitor statistics: GoatCounter (https://www.goatcounter.com). No cookies and no IP addresses are stored, so no
     consent banner is needed. All four sites count into one dashboard, https://wintherscoming.goatcounter.com,
     with the host name in front of each path (cmb.wintherscoming.no/index.php, ...). Visits from localhost are ignored.
     To stop counting your own visits: open any page with #toggle-goatcounter at the end of the address, once per browser. -->
<script>window.goatcounter = {path: function(p) { return location.host + p; }};</script>
<script data-goatcounter="https://wintherscoming.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>

<!-- Google code prettify -->
<script src="https://cdn.jsdelivr.net/gh/google/code-prettify@master/loader/run_prettify.js"></script>
<style>
  .prettyprint ol.linenums > li { list-style-type: decimal; }
</style>  
