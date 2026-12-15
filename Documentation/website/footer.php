<footer class="footer-wrapper">
  <div class="container">
    <div class="row">
      <div class="col-xs-12">
        <h4 class="text-uppercase font-weight-bold">About</h4>
        <p>This library was developed at the <a href="https://www.mn.uio.no/astro/english/" style="display: inline">Institute for Theoretical Astrophysics</a> University of Oslo. It also contains things I made when I was a postdoc of Pedro Ferreira at the <a href="https://www2.physics.ox.ac.uk/research/beecroft-institute-of-particle-astrophysics-and-cosmology" style="display: inline">Beecroft Institute</a> University of Oxford and of Kazuya Koyama at the <a href="https://www.icg.port.ac.uk/" style="display: inline">ICG</a> University of Portsmouth. The source code is available on <a href="https://github.com/HAWinther/FML" style="display: inline">GitHub</a>.</p>
        <!-- Search box like the one on cmb.wintherscoming.no. That one uses a FreeFind account which only indexes the cmb site,
             so this one asks Google for results from fml.wintherscoming.no only (no account needed) -->
        <form class="footer-search" action="https://www.google.com/search" method="get" accept-charset="utf-8" target="_self">
          <input type="hidden" name="as_sitesearch" value="fml.wintherscoming.no">
          <input type="text" name="q" size="15" aria-label="Search this site">
          <input type="submit" value="Search this site">
        </form>

        <p><a href="feedback.php?page=<?php echo rawurlencode(substr($_SERVER['REQUEST_URI'] ?? '', 0, 500)); ?>">Feedback or ask a question</a></p>
        <p class="footer-contact">
          <a href="https://www.wintherscoming.no/"><img src="images/winther.png" alt="Hans A. Winther" width="25" height="25" style="width:25px;height:25px"></a><a href="https://www.wintherscoming.no/">Hans A. Winther</a>, <a href="mailto:h.a.winther@astro.uio.no">h.a.winther@astro.uio.no</a>
        </p>
      </div>
    </div>
  </div>
</footer>

<!-- Bootstrap's JavaScript (needs jQuery): makes the menu button work on phones -->
<script src='https://cdnjs.cloudflare.com/ajax/libs/jquery/3.7.1/jquery.min.js'></script>
<script src='https://cdnjs.cloudflare.com/ajax/libs/twitter-bootstrap/3.4.1/js/bootstrap.min.js'></script>

<!--
<footer class="footer-wrapper">
  <div class="container">

    <div class="row">
      <div class="col-xs-3">
        <div class="footer-logo">
          <a href="https://www.wintherscoming.no/">
            <img src="images/winther.png" alt="logo" style="border: 2px solid black;" width="100px">
          </a>
        </div>
      </div>

      <div class="col-xs-6">
        <h4 class="text-uppercase font-weight-bold">About</h4>
  <p>This library was developed at the <a href="https://www.mn.uio.no/astro/english/" style="display: inline">Institute for Theoretical Astrophysics</a> University of Oslo. It also contains things I made when I was a postdoc of Pedro Ferreira at the <a href="https://www2.physics.ox.ac.uk/research/beecroft-institute-of-particle-astrophysics-and-cosmology" style="display: inline">Beecroft Institute</a> University of Oxford and of Kazuya Koyama at the <a href="https://www.icg.port.ac.uk/" style="display: inline">ICG</a> University of Portsmouth. 
  </p>
      </div>

      <div class="col-xs-3">
        <h4 class="text-uppercase font-weight-bold">E-mail</h4>
        <p>
        <a href="mailto:h.a.winther@astro.uio.no">Contact</a></br>
        </p>
      </div>
    </div>
  </div>

  <div class="container text-center">
    <div class="row">
      <div clas="col-xs-12">
        <p>
        <a href="https://www.wintherscoming.no/">Hans A. Winther, 2020</a>
        </p>
      </div>
    </div>
  </div>
</footer>
-->

